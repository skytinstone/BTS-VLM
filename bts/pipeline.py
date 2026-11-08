"""End-to-end experiment pipeline (notebooks/00_run_all.ipynb runs a suite of models with it).

Stages of one model (all resumable, artifacts pushed to GitHub when each stage is done):
    diagnosis    BTS score: example, caption length, POPE AUROC                     -> Fig 2, Fig 3, Table 2
    decoding     tau sweep, then alpha x gamma grid, on POPE *validation* questions -> Fig 4, Table 5, Table A2
                 + qualitative examples with the selected setting                    -> Fig 5
    eval_base    POPE test x {greedy, VCD, always-on, TGSC, TGSC-all, TGSC-noise}
    chair_base   CHAIR on COCO val2014 x {greedy, VCD, TGSC}
    train        data cache -> blind pairs -> PAPO (LoRA)                            -> Fig A1, Table A1
    eval_papo    POPE test x {greedy, TGSC} with the PAPO adapter
    chair_papo   CHAIR x {greedy, TGSC} with the PAPO adapter
    ablation     extra PAPO runs (e.g. lambda = 0), each from a freshly loaded model
    final        main / ablation / statistics / CHAIR tables + ablation figure        -> Table 3, 4, 6, 7, Fig 6
"""
from __future__ import annotations

import contextlib
import gc
import json
import math
from dataclasses import dataclass, field, replace

from .monitor import Monitor

ALL_STAGES = ("diagnosis", "decoding", "eval_base", "chair_base", "train", "eval_papo", "chair_papo",
              "ablation", "final")
METHOD_NAMES = {"greedy": "Greedy", "vcd": "VCD", "always": "Always-on (blind)", "tgsc": "TGSC",
                "tgsc_all": "TGSC (gate: all tokens)", "tgsc_noise": "TGSC (noise contrast)"}


def _show(obj):
    try:
        from IPython.display import display
        display(obj)
    except Exception:
        print(obj)


def lam_tag(lam: float) -> str:
    return f"papo_lam{lam}".replace(".", "p")


# ====================================================================== config
@dataclass
class Config:
    run_name: str = "llava15-7b_v4"
    model_id: str = "llava-hf/llava-1.5-7b-hf"
    stages: tuple = ALL_STAGES
    splits: tuple = ("random", "popular", "adversarial")
    batch_size: int = 16               # POPE / diagnosis batch
    # diagnosis
    n_diag_pope: int = 1000
    n_caption: int = 50
    # decoding (selected on POPE-adversarial *validation* questions)
    n_sweep: int = 600
    taus: tuple = (0.2, 0.35, 0.5, 0.65, 0.8)
    pmi_deltas: tuple = (0.0, 0.1, 0.25, 0.5)   # PMI gate: fires when PMI < -delta
    alphas: tuple = (1.0, 2.0, 3.0)
    gammas: tuple = (0.1, 0.01)        # plausibility cut-off (code arg: beta)
    gate_on: str = "content"
    n_qualitative: int = 3
    decode_from: str | None = None     # take tau/alpha/gamma from another run of the same model
    # POPE test
    n_eval: int = 2400                 # per split; n_eval + n_sweep <= 3000
    base_modes: tuple = ("greedy", "vcd", "always", "tgsc")
    papo_modes: tuple = ("greedy", "tgsc")
    # CHAIR
    chair_n: int = 500
    chair_max_tokens: int = 512
    chair_batch_size: int = 8
    chair_base_modes: tuple = ("greedy", "vcd", "always", "tgsc")
    chair_papo_modes: tuple = ("greedy", "tgsc")
    data_root: str = "/content/drive/MyDrive/BTS-VLM/data"
    # training
    train_dataset: str = "lmms-lab/VQAv2"
    train_split: str = "validation"
    n_train: int = 3000
    lam: float = 1.0
    ablation_lams: tuple = ()          # e.g. (0.0,): extra PAPO runs from a fresh model
    lora_r: int = 16
    lora_alpha: int = 32
    train_hp: dict = field(default_factory=lambda: dict(
        epochs=1, lr=5e-5, beta=0.1, grad_accum=8, save_every=25, sync_every_min=30))

    @property
    def tag(self) -> str:
        return lam_tag(self.lam)

    def quick(self) -> "Config":
        """Tiny smoke-test version (separate run directory, ~minutes per model)."""
        hp = dict(self.train_hp, save_every=2, sync_every_min=5)
        return replace(self, run_name=self.run_name + "_quick", n_diag_pope=24, n_caption=4,
                       n_sweep=24, taus=(0.35, 0.65), pmi_deltas=(0.0, 0.25), alphas=(1.0, 3.0), gammas=(0.1, 0.01),
                       n_qualitative=1, n_eval=24, chair_n=8, chair_max_tokens=48, n_train=48,
                       train_hp=hp, decode_from=(self.decode_from + "_quick") if self.decode_from else None)


# ====================================================================== pipeline
class Pipeline:
    def __init__(self, cfg: Config, model, processor, run, loader=None):
        """loader: () -> (model, processor); needed for the 'ablation' stage (fresh model)."""
        assert cfg.n_eval + cfg.n_sweep <= 3000, "POPE test/val questions would overlap"
        self.cfg, self.model, self.processor, self.run, self.loader = cfg, model, processor, run, loader
        self.active_adapter = None
        self.mon = Monitor(f"BTS pipeline — {cfg.run_name}", run=run, stages=self.stage_labels())

    # ------------------------------------------------------------ names
    def _tau_configs(self):
        return [("greedy", None), ("always", None)] + [("tgsc", t) for t in self.cfg.taus]

    @staticmethod
    def _dec_name(mode, tau):
        return f"dec_{mode}" + (f"_tau{tau}" if tau is not None else "")

    @staticmethod
    def _pmi_name(d):
        return f"dec_pmi_d{d}"

    @staticmethod
    def _grid_name(a, g):
        return f"dec_grid_a{a}_g{g}"

    @staticmethod
    def _eval_key(model_tag, split, mode):
        return f"eval_{model_tag}_{split}_{mode}"

    @staticmethod
    def _chair_key(model_tag, mode):
        return f"chair_{model_tag}_{mode}"

    def _model_tags(self):
        return ["base", "papo"] + [lam_tag(l) for l in self.cfg.ablation_lams]

    def _modes_for(self, model_tag):
        return self.cfg.base_modes if model_tag == "base" else self.cfg.papo_modes

    def stage_labels(self) -> dict:
        c, S = self.cfg, set(self.cfg.stages)
        st = {}
        if "diagnosis" in S:
            st.update({"diag_example": "진단·예시", "diag_captions": "진단·캡션"})
            st.update({f"diag_pope_{s}": f"진단·POPE {s}" for s in c.splits})
            st["diag_figures"] = "진단·그림"
        if "decoding" in S:
            st.update({self._dec_name(m, t): f"τ {m}" + (f" {t}" if t is not None else "")
                       for m, t in self._tau_configs()})
            st.update({self._pmi_name(d): f"PMI δ={d}" for d in c.pmi_deltas})
            st.update({self._grid_name(a, g): f"α{a}·γ{g}" for a in c.alphas for g in c.gammas})
            st.update({"dec_figures": "디코딩·선택", "dec_qualitative": "디코딩·정성"})
        if "eval_base" in S:
            st.update({self._eval_key("base", s, m): f"POPE base·{s}·{m}" for s in c.splits for m in c.base_modes})
        if "chair_base" in S:
            st.update({self._chair_key("base", m): f"CHAIR base·{m}" for m in c.chair_base_modes})
        if "train" in S:
            st.update({"cache": "학습 데이터", "pairs": "선호 쌍", f"train_{c.tag}": "PAPO 학습",
                       f"figures_{c.tag}": "학습 그림"})
        if "eval_papo" in S:
            st.update({self._eval_key("papo", s, m): f"POPE papo·{s}·{m}" for s in c.splits for m in c.papo_modes})
        if "chair_papo" in S:
            st.update({self._chair_key("papo", m): f"CHAIR papo·{m}" for m in c.chair_papo_modes})
        if "ablation" in S:
            for l in c.ablation_lams:
                t = lam_tag(l)
                st[f"train_{t}"] = f"PAPO λ={l}"
                st.update({self._eval_key(t, s, m): f"POPE λ={l}·{s}·{m}" for s in c.splits for m in c.papo_modes})
        if "final" in S:
            st["eval_tables"] = "최종 표·그림"
        return st

    # ------------------------------------------------------------ decoding settings
    def best(self) -> dict:
        """tau/alpha/gamma selected on validation questions (own run, or cfg.decode_from)."""
        s = self.run.state().get("dec_figures")
        if s is None and self.cfg.decode_from:
            p = self.run.dir.parent / self.cfg.decode_from / "state.json"
            if p.exists():
                s = json.loads(p.read_text(encoding="utf-8")).get("dec_figures")
        s = s or {}
        return dict(gate=s.get("best_gate", "bts"), tau=s.get("best_tau", 0.5),
                    alpha=s.get("best_alpha", self.cfg.alphas[0]),
                    gamma=s.get("best_gamma", self.cfg.gammas[0]))

    def mode_kwargs(self, name: str, **override) -> dict:
        """Decoding kwargs of a named method (registry used by every evaluation)."""
        b = {**self.best(), **override}
        tgsc = dict(mode="tgsc", contrast="blind", tau=b["tau"], alpha=b["alpha"], beta=b["gamma"],
                    gate_on=self.cfg.gate_on, gate_signal=b["gate"])
        table = {
            "greedy": dict(mode="greedy", track_bts=False),      # true baseline: no contrast stream
            "vcd": dict(mode="always", contrast="noise", alpha=1.0, beta=0.1),   # VCD defaults
            "always": dict(mode="always", contrast="blind", alpha=b["alpha"], beta=b["gamma"]),
            "tgsc": tgsc,
            "tgsc_all": {**tgsc, "gate_on": "all"},
            "tgsc_noise": {**tgsc, "contrast": "noise"},
        }
        return dict(table[name])

    # ------------------------------------------------------------ adapters
    def _base_ctx(self):
        """Run the *base* model even after a LoRA adapter has been attached."""
        if self.active_adapter is not None and hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    def _adapter_name(self, model_tag):
        return self.cfg.tag if model_tag == "papo" else model_tag

    def attach_adapter(self, model_tag: str = "papo") -> bool:
        name = self._adapter_name(model_tag)
        if self.active_adapter == name:
            return True
        if self.active_adapter is not None:
            self.reload()
        path = self.run.path(f"adapter_{name}")
        if not path.exists():
            return False
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.model, str(path)).eval()
        self.active_adapter = name
        return True

    def reload(self):
        """Fresh base model (drops any adapter)."""
        if self.loader is None:
            raise RuntimeError("Pipeline(loader=...) is needed to reload the model")
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        self.model, self.processor = self.loader()
        self.active_adapter = None

    # ================================================================== diagnosis
    def diagnosis(self):
        import pandas as pd
        import requests
        from PIL import Image
        from sklearn.metrics import roc_auc_score

        from . import plots
        from .decoding import generate, generate_batch
        from .pope import evaluate, load_pope, pope_keys
        from .runtime import resumable_map

        c, run, mon = self.cfg, self.run, self.mon
        m, p = self.model, self.processor
        with self._base_ctx():
            if not run.is_done("diag_example"):
                url = "http://images.cocodataset.org/val2017/000000039769.jpg"
                image = Image.open(requests.get(url, stream=True, timeout=30).raw).convert("RGB")
                mon.start("diag_example", total=1)
                r = generate(m, p, image, "Describe this image in detail.", mode="greedy", max_new_tokens=80)
                mon.update(1)
                mon.finish()
                run.save_json(dict(text=r.text, tokens=r.tokens, bts=r.bts, content=r.content), "diag_example")
                run.save_fig(plots.token_bts(r.tokens, r.bts, r.content), "diag_token_bts",
                             stage="diag_example", paper="Figure 2",
                             caption="Per-token BTS score on a COCO caption (red: content tokens).")
                run.complete("diag_example", monitor=mon)

            cap_ds = load_pope("random", n=c.n_caption, seed=1)

            def caption_batch(exs, keys):
                rs = generate_batch(m, p, [e["image"].convert("RGB") for e in exs],
                                    ["Describe this image in detail."] * len(exs), mode="greedy",
                                    max_new_tokens=96)
                return [dict(text=r.text, bts=r.bts, content=r.content) for r in rs]

            def live(rs):
                vals = [b for r in rs for b, ci in zip(r["bts"], r.get("content", [])) if ci]
                return dict(mean_content_bts=sum(vals) / len(vals)) if vals else {}

            cap_recs = resumable_map(cap_ds, pope_keys(cap_ds), None, run.log("diag_captions"),
                                     monitor=mon, stage="diag_captions", run=run, metric_fn=live,
                                     batch_fn=caption_batch, batch_size=c.chair_batch_size)
            run.complete("diag_captions", monitor=mon, sync=False)

            diag = {}
            for s in c.splits:
                _, recs = evaluate(m, p, load_pope(s, n=c.n_diag_pope), mode="greedy", run=run,
                                   monitor=mon, name=f"diag_pope_{s}", max_new_tokens=3,
                                   batch_size=c.batch_size)
                diag[s] = recs
                run.complete(f"diag_pope_{s}", monitor=mon)

        rows, curves = [], {}
        for s, recs in diag.items():
            recs = [r for r in recs if r.get("bts0") is not None]
            y = [int(r["pred"] != r["label"]) for r in recs]
            fp = [int(r["pred"] == "yes" and r["label"] == "no") for r in recs]
            sc = [r["bts0"] for r in recs]
            neg_pmi = [-r["pmi0"] for r in recs]
            no = [int(r["pred"] == "no") for r in recs]
            curves[s] = (y, sc)

            def auc(t, v, keep=None):
                idx = [i for i in range(len(t)) if keep is None or no[i] == keep]
                tt, vv = [t[i] for i in idx], [v[i] for i in idx]
                return roc_auc_score(tt, vv) if 0 < sum(tt) < len(tt) else float("nan")

            # Errors are mostly "No" answers, so every score is also reported within each answer polarity.
            rows.append(dict(split=s, n=len(y), error_rate=sum(y) / len(y), fp_rate=sum(fp) / len(fp),
                             auroc=auc(y, sc), auroc_fp=auc(fp, sc), auroc_answer_no=auc(y, no),
                             auroc_yes=auc(y, sc, 0), auroc_no=auc(y, sc, 1),
                             auroc_pmi=auc(y, neg_pmi), auroc_pmi_yes=auc(y, neg_pmi, 0),
                             auroc_pmi_no=auc(y, neg_pmi, 1)))
        auroc = pd.DataFrame(rows).set_index("split")
        _show(auroc)
        run.save_table(auroc, "diag_auroc", stage="diag_figures", paper="Table 2",
                       caption="AUROC of the BTS score for detecting hallucinated POPE answers "
                               "(all errors and false positives only).")
        last = c.splits[-1]
        run.save_fig(plots.bts_hist(curves[last][1], curves[last][0]), "diag_bts_hist",
                     stage="diag_figures", paper="Figure 3(a)",
                     caption=f"BTS score for correct vs. hallucinated answers (POPE {last}).")
        series = [[b if ci else math.nan for b, ci in zip(r["bts"], r.get("content", [True] * len(r["bts"])))]
                  for r in cap_recs if r["bts"]]
        run.save_fig(plots.bts_over_length(series), "diag_bts_over_length", stage="diag_figures",
                     paper="Figure 3(b)", caption="Mean BTS score of content tokens over generation steps.")
        valid = {s: v for s, v in curves.items() if 0 < sum(v[0]) < len(v[0])}
        if valid:
            run.save_fig(plots.bts_roc(valid), "diag_bts_roc", stage="diag_figures", paper="Figure 3(c)",
                         caption="ROC of BTS-based hallucination detection on POPE.")
        run.complete("diag_figures", monitor=mon, auroc=auroc["auroc"].round(4).to_dict())
        return auroc

    # ================================================================== decoding
    def decoding(self):
        import pandas as pd

        from . import plots
        from .decoding import generate
        from .pope import evaluate, load_pope

        c, run, mon = self.cfg, self.run, self.mon
        m, p = self.model, self.processor
        a0, g0 = c.alphas[0], c.gammas[0]
        val_ds = load_pope("adversarial", n=c.n_sweep, part="val")   # disjoint from the test questions
        with self._base_ctx():
            greedy_recs = []

            def help_harm(recs):
                by_id = {r["id"]: r for r in greedy_recs}
                ok = lambda r: r["pred"] == r["label"]
                pairs = [(by_id[r["id"]], r) for r in recs if r["id"] in by_id]
                return dict(help=sum(not ok(x) and ok(y) for x, y in pairs),
                            harm=sum(ok(x) and not ok(y) for x, y in pairs))

            def sweep(name, mode, gate, t, a, g):
                kw = self.mode_kwargs(mode, tau=t if t is not None else 0.5, alpha=a, gamma=g,
                                      gate=gate if gate != "-" else "bts")
                res, recs = evaluate(m, p, val_ds, run=run, monitor=mon, name=name,
                                     batch_size=c.batch_size, **kw)
                if mode == "greedy":
                    greedy_recs.extend(recs)
                run.complete(name, monitor=mon, sync=False)
                return dict(mode=mode, gate=gate, tau=t, alpha=a, gamma=g, **res, **help_harm(recs))

            rank = dict(by=["f1", "harm", "help", "gate_rate"], ascending=[False, True, False, True])
            tau_rows = [sweep(self._dec_name(mo, t), mo, "bts" if mo == "tgsc" else "-", t, a0, g0)
                        for mo, t in self._tau_configs()]
            tau_rows += [sweep(self._pmi_name(d), "tgsc", "pmi", d, a0, g0) for d in c.pmi_deltas]
            tau_df = pd.DataFrame(tau_rows)
            top = tau_df[tau_df["mode"] == "tgsc"].sort_values(**rank).iloc[0]
            best_gate, best_tau = str(top["gate"]), float(top["tau"])
            grid_df = pd.DataFrame([sweep(self._grid_name(a, g), "tgsc", best_gate, best_tau, a, g)
                                    for a in c.alphas for g in c.gammas])
            bg = grid_df.sort_values(**rank).iloc[0]
            best = dict(best_gate=best_gate, best_tau=best_tau, best_alpha=float(bg["alpha"]),
                        best_gamma=float(bg["gamma"]))

        cols = ["mode", "gate", "tau", "alpha", "gamma", "accuracy", "f1", "yes_ratio", "fp", "fn",
                "help", "harm", "gate_rate", "latency_ms"]
        _show(tau_df[cols])
        _show(grid_df[cols])
        run.save_table(tau_df[cols], "dec_tau_sweep", stage="dec_figures", paper="Table 5", index=False,
                       caption="BTS and PMI gates on POPE-adversarial validation questions; help/harm count "
                               "answers fixed/broken relative to greedy decoding.")
        run.save_table(grid_df[cols], "dec_alpha_gamma", stage="dec_figures", paper="Table A2", index=False,
                       caption="Contrast strength alpha and plausibility gamma at the selected gate (validation).")
        run.save_fig(plots.tau_sensitivity(tau_df[tau_df["gate"] != "pmi"]), "dec_tau_sensitivity",
                     stage="dec_figures", paper="Figure 4",
                     caption="Sensitivity of TGSC to the BTS gate threshold tau (validation).")
        run.complete("dec_figures", monitor=mon, **best)
        print("selected on validation:", best)

        if not run.is_done("dec_qualitative"):
            q = "Describe this image in detail."
            qual_ds = load_pope("adversarial", n=c.n_qualitative, seed=7)
            modes = ("greedy", "vcd", "tgsc")
            mon.start("dec_qualitative", total=len(qual_ds) * len(modes))
            out = []
            with self._base_ctx():
                for i in range(len(qual_ds)):
                    img = qual_ds[i]["image"].convert("RGB")
                    texts = {}
                    for mode in modes:
                        r = generate(m, p, img, q, max_new_tokens=80, keys=[f"qual{i}"],
                                     **self.mode_kwargs(mode))
                        texts[mode] = r.text
                        mon.update(1)
                    out.append(texts)
                    run.save_fig(plots.qualitative(img, texts, q), f"dec_qualitative_{i}",
                                 stage="dec_qualitative", paper="Figure 5",
                                 caption="Greedy vs. VCD vs. TGSC decoding on the same image.")
            mon.finish()
            run.save_json(out, "dec_qualitative")
            run.complete("dec_qualitative", monitor=mon)
        return tau_df, grid_df

    # ================================================================== POPE test
    def evaluate(self, model_tag: str = "base"):
        from .pope import evaluate, load_pope

        c, run, mon = self.cfg, self.run, self.mon
        if model_tag != "base" and not self.attach_adapter(model_tag):
            print(f"⚠️ adapter for '{model_tag}' not found — train first.")
            return []
        ctx = self._base_ctx() if model_tag == "base" else contextlib.nullcontext()
        rows = []
        with ctx:
            for s in c.splits:
                ds = load_pope(s, n=c.n_eval, part="test")
                for mode in self._modes_for(model_tag):
                    k = self._eval_key(model_tag, s, mode)
                    res, _ = evaluate(self.model, self.processor, ds, run=run, monitor=mon, name=k,
                                      batch_size=c.batch_size, **self.mode_kwargs(mode))
                    rows.append(dict(model=model_tag, split=s, mode=mode, **res))
                    run.complete(k, monitor=mon)
        return rows

    # ================================================================== CHAIR
    def chair(self, model_tag: str = "base"):
        from .chair import CocoImages, evaluate_chair, load_coco_val2014

        c, run, mon = self.cfg, self.run, self.mon
        if model_tag != "base" and not self.attach_adapter(model_tag):
            print(f"⚠️ adapter for '{model_tag}' not found — train first.")
            return []
        gt = load_coco_val2014(c.data_root)
        images = CocoImages(gt, c.chair_n, c.data_root, seed=0)
        images.prefetch()   # keep image download time out of the latency measurements
        modes = c.chair_base_modes if model_tag == "base" else c.chair_papo_modes
        ctx = self._base_ctx() if model_tag == "base" else contextlib.nullcontext()
        rows = []
        with ctx:
            for mode in modes:
                k = self._chair_key(model_tag, mode)
                res, _ = evaluate_chair(self.model, self.processor, images, run=run, monitor=mon, name=k,
                                        max_new_tokens=c.chair_max_tokens, batch_size=c.chair_batch_size,
                                        **self.mode_kwargs(mode))
                rows.append(dict(model=model_tag, mode=mode, **res))
                run.complete(k, monitor=mon)
        return rows

    # ================================================================== training
    def train(self, lam: float | None = None):
        import pandas as pd
        from datasets import load_dataset

        from . import plots
        from .papo import SHORT_ANSWER, add_lora, build_pairs, cache_samples, train_papo

        c, run, mon = self.cfg, self.run, self.mon
        lam = c.lam if lam is None else lam
        tag = lam_tag(lam)
        model_tag = "papo" if lam == c.lam else tag
        if run.is_done(f"train_{tag}"):
            print(f"✅ PAPO ({tag}) already trained.")
            return
        if self.active_adapter is not None:
            self.reload()

        def train_iter():
            ds = load_dataset(c.train_dataset, split=c.train_split, streaming=True)
            for ex in ds:
                ans = ex.get("multiple_choice_answer") or ex.get("answer")
                if not ans or str(ans).lower() in {"yes", "no"}:
                    continue
                yield dict(image=ex["image"], question=f"{ex['question'].strip()} {SHORT_ANSWER}",
                           answer=str(ans))

        samples = cache_samples(run, train_iter(), c.n_train, monitor=mon)
        run.complete("cache", monitor=mon, n=len(samples), sync=False)
        pairs, stats = build_pairs(self.model, self.processor, samples, run=run, monitor=mon)
        print("pair statistics:", stats)
        run.save_json(stats, "pair_stats")
        if not pairs:
            raise RuntimeError(f"선호 쌍이 0개입니다 (통계: {stats}).")
        if not run.is_done("pairs"):
            ex = pd.DataFrame(pairs[:8])[["question", "chosen", "rejected"]]
            ex["question"] = ex["question"].str.replace(f" {SHORT_ANSWER}", "", regex=False)
            _show(ex)
            run.save_table(ex, "pairs_examples", stage="pairs", paper="Table A1", index=False,
                           caption="Examples of PAPO preference pairs (rejected = blind response).")
            run.complete("pairs", monitor=mon, n_pairs=len(pairs),
                         prior_answerable_rate=round(stats["prior_answerable_rate"], 4))

        self.model = add_lora(self.model, r=c.lora_r, alpha=c.lora_alpha)
        hp = dict(c.train_hp)
        train_papo(self.model, self.processor, pairs, run=run, monitor=mon, tag=tag,
                   stage=f"train_{tag}", lam=lam, **hp)
        self.model.save_pretrained(run.path(f"adapter_{tag}"))
        self.active_adapter = tag
        run.complete(f"train_{tag}", monitor=mon, lam=lam, **hp)
        hist = sorted(run.log(f"{tag}_history", key="step").records(), key=lambda r: r["step"])
        if hist:
            run.save_fig(plots.training_curves(hist), f"train_curves_{tag}", stage=f"figures_{tag}",
                         paper="Figure A1",
                         caption=f"PAPO training curves (lambda={lam}): loss, margin, mean BTS weight.")
        run.complete(f"figures_{tag}", monitor=mon)
        return model_tag

    # ================================================================== final tables
    def final_tables(self):
        import numpy as np
        import pandas as pd

        from . import plots
        from .chair import chair_metrics
        from .pope import summarize
        from .stats import bootstrap_ci, bootstrap_metric_ci, f1_from, mcnemar_exact, paired_diff_ci

        c, run, mon = self.cfg, self.run, self.mon
        b = self.best()

        def label(tag, mode):
            if tag == "base":
                return METHOD_NAMES[mode]
            prefix = "PAPO" if tag == "papo" else f"PAPO (λ={tag[8:].replace('p', '.')})"
            return prefix if mode == "greedy" else f"{prefix} + {METHOD_NAMES[mode]}"

        # ---------------- POPE
        logs = {}
        for tag in self._model_tags():
            for s in c.splits:
                for mode in self._modes_for(tag):
                    recs = run.log(self._eval_key(tag, s, mode)).records()
                    if recs:
                        logs[(tag, s, mode)] = recs
        if not logs:
            print("평가 결과가 없습니다.")
            return None
        rows, stat_rows = [], []
        for (tag, s, mode), recs in logs.items():
            rows.append(dict(model=tag, split=s, mode=mode, method=label(tag, mode), **summarize(recs)))
            base = logs.get(("base", s, "greedy"))
            by_id = {r["id"]: r for r in recs}
            preds = [r["pred"] for r in recs]
            labs = [r["label"] for r in recs]
            correct = [int(r["pred"] == r["label"]) for r in recs]
            acc_lo, acc_hi = bootstrap_ci(correct)
            f1_lo, f1_hi = bootstrap_metric_ci(lambda idx: f1_from(preds, labs, idx), len(recs))
            row = dict(model=tag, split=s, method=label(tag, mode), n=len(recs),
                       acc=float(np.mean(correct)), acc_lo=acc_lo, acc_hi=acc_hi,
                       f1=f1_from(preds, labs), f1_lo=f1_lo, f1_hi=f1_hi)
            if base is not None and not (tag == "base" and mode == "greedy"):
                ids = [r["id"] for r in base if r["id"] in by_id]
                a = [int(r["pred"] == r["label"]) for r in base if r["id"] in by_id]
                bb = [int(by_id[i]["pred"] == by_id[i]["label"]) for i in ids]
                d, dlo, dhi = paired_diff_ci(a, bb)
                n_base_only, n_method_only, pval = mcnemar_exact(a, bb)
                row.update(d_acc=d, d_acc_lo=dlo, d_acc_hi=dhi, base_only=n_base_only,
                           method_only=n_method_only, p_mcnemar=pval)
            stat_rows.append(row)
        df = pd.DataFrame(rows)
        order = list(dict.fromkeys(label(t, m) for t in self._model_tags() for m in self._modes_for(t)))
        main = df.pivot_table(index="method", columns="split", values=["accuracy", "f1"]).round(4)
        main = main.reindex([o for o in order if o in main.index])
        _show(main)
        run.save_table(main, "main_pope", stage="eval_tables", paper="Table 3",
                       caption=f"POPE test results (N={c.n_eval} per split; tau={b['tau']}, alpha={b['alpha']}, "
                               f"gamma={b['gamma']} selected on validation).")
        abl = df[["method", "split", "accuracy", "f1", "yes_ratio", "fp", "fn", "gate_rate", "latency_ms"]]
        run.save_table(abl, "ablation_pope", stage="eval_tables", paper="Table 4", index=False,
                       caption="POPE test: all methods, with false positives/negatives, gate rate and latency.")
        st = pd.DataFrame(stat_rows)
        _show(st)
        run.save_table(st, "stats_pope", stage="eval_tables", paper="Table 6", index=False,
                       caption="POPE accuracy/F1 with 95% bootstrap CIs; accuracy difference to Greedy with a "
                               "paired bootstrap CI and an exact McNemar test.")
        ab = df[(df["mode"].isin(["greedy", "tgsc"])) & (df["model"].isin(["base", "papo"]))].copy()
        ab["model"] = ab["model"].astype(str)
        if len(ab):
            run.save_fig(plots.ablation_bars(ab, "f1"), "ablation_bars", stage="eval_tables",
                         paper="Figure 6", caption="Complementarity of PAPO and TGSC on POPE F1.")

        # ---------------- CHAIR
        crow = []
        for tag in ("base", "papo"):
            modes = c.chair_base_modes if tag == "base" else c.chair_papo_modes
            base = run.log(self._chair_key("base", "greedy")).records()
            base_h = {r["id"]: bool(r["hallucinated"]) for r in base}
            for mode in modes:
                recs = run.log(self._chair_key(tag, mode)).records()
                if not recs:
                    continue
                mtr = chair_metrics(recs)
                hs = [int(bool(r["hallucinated"])) for r in recs]
                s_lo, s_hi = bootstrap_ci(hs)
                i_lo, i_hi = bootstrap_metric_ci(
                    lambda idx: (sum(len(recs[j]["hallucinated"]) for j in idx)
                                 / max(1, sum(len(recs[j]["mentioned"]) for j in idx))), len(recs))
                row = dict(method=label(tag, mode), **mtr, chair_s_lo=s_lo, chair_s_hi=s_hi,
                           chair_i_lo=i_lo, chair_i_hi=i_hi)
                if base_h and not (tag == "base" and mode == "greedy"):
                    ids = [r["id"] for r in recs if r["id"] in base_h]
                    # "correct" = caption without hallucination
                    a = [int(not base_h[i]) for i in ids]
                    mh = {r["id"]: bool(r["hallucinated"]) for r in recs}
                    bb = [int(not mh[i]) for i in ids]
                    _, _, row["p_mcnemar_chair_s"] = mcnemar_exact(a, bb)
                crow.append(row)
        if crow:
            cdf = pd.DataFrame(crow)
            _show(cdf)
            run.save_table(cdf, "chair", stage="eval_tables", paper="Table 7", index=False,
                           caption=f"CHAIR on {c.chair_n} COCO val2014 images (max {c.chair_max_tokens} tokens), "
                                   "with 95% bootstrap CIs and McNemar tests on CHAIR_S against Greedy.")
        run.complete("eval_tables", monitor=mon)
        return main

    # ================================================================== all
    def run_all(self):
        S = set(self.cfg.stages)
        if "diagnosis" in S:
            self.diagnosis()
        if "decoding" in S:
            self.decoding()
        if "eval_base" in S:
            self.evaluate("base")
        if "chair_base" in S:
            self.chair("base")
        if "train" in S:
            self.train()
        if "eval_papo" in S:
            self.evaluate("papo")
        if "chair_papo" in S:
            self.chair("papo")
        if "ablation" in S:
            for lam in self.cfg.ablation_lams:
                self.train(lam)
                self.evaluate(lam_tag(lam))
        if "final" in S:
            return self.final_tables()


# ====================================================================== suite
def default_suite() -> list:
    """About 10 A100 hours: everything on 7B; decoding on POPE only for the other two models."""
    other = dict(stages=("diagnosis", "decoding", "eval_base", "final"),
                 base_modes=("greedy", "vcd", "tgsc"))
    return [
        Config(run_name="llava15-7b_v4", model_id="llava-hf/llava-1.5-7b-hf", ablation_lams=(0.0,)),
        Config(run_name="llava15-13b_v4", model_id="llava-hf/llava-1.5-13b-hf", n_diag_pope=300, **other),
        Config(run_name="llava16-mistral7b_v4", model_id="llava-hf/llava-v1.6-mistral-7b-hf",
               n_diag_pope=300, n_sweep=300, n_eval=1000, alphas=(1.0,), gammas=(0.1,),
               batch_size=8, chair_batch_size=4, **other),
    ]


def run_suite(cfgs, quick: bool = False, root: str | None = None, repo_dir: str | None = None,
              dtype=None, load_in_4bit: bool = False):
    """Run several model configs one after another (one model in GPU memory at a time).

    Each config has its own run directory, so the suite can be interrupted and resumed anywhere.
    """
    import torch

    from .model import load_model
    from .runtime import Run

    dtype = dtype or torch.bfloat16
    kw = {} if root is None else dict(root=root)
    if repo_dir is not None:
        kw["repo_dir"] = repo_dir
    done = []
    for cfg in cfgs:
        cfg = cfg.quick() if quick else cfg
        run = Run(cfg.run_name, **kw)
        if run.is_done("suite_done"):
            print(f"✅ {cfg.run_name}: already complete — skip")
            done.append(cfg.run_name)
            continue
        print(f"\n{'=' * 70}\n▶ {cfg.run_name}  ({cfg.model_id})\n{'=' * 70}")
        loader = lambda c=cfg: load_model(c.model_id, dtype=dtype, load_in_4bit=load_in_4bit)
        model, processor = loader()
        pipe = Pipeline(cfg, model, processor, run, loader=loader)
        try:
            pipe.run_all()
        except BaseException:
            import traceback
            err = run.path("logs", "error.txt")
            err.write_text(traceback.format_exc(), encoding="utf-8")
            print(f"❌ {cfg.run_name}: error saved to {err} (pushed to GitHub results/{cfg.run_name}/logs/)")
            run.sync(f"[{cfg.run_name}] ERROR — see logs/error.txt")
            raise
        run.complete("suite_done")
        done.append(cfg.run_name)
        del pipe, model, processor
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return done
