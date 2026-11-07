"""End-to-end experiment pipeline (used by notebooks/00_run_all.ipynb and the per-stage notebooks).

Order (one model load, base-model stages first):
    1. diagnosis()          BTS score: example, captions, POPE AUROC          -> Fig 2, Fig 3, Table 2
    2. decoding()           tau sweep + alpha x gamma grid on POPE *val*,      -> Fig 4, Fig 5, Table 5
                            then qualitative examples with the selected setting
    3. evaluate("base")     POPE test x {greedy, always-on, tgsc} on the base model
    4. train()              data cache -> blind pairs -> PAPO (LoRA)          -> Fig A1, Table A1
    5. evaluate("papo")     POPE test x {greedy, tgsc} with the PAPO adapter
    6. final_tables()       main / ablation tables + ablation figure          -> Table 3, Table 4, Fig 6

Hyper-parameters are selected on POPE questions disjoint from the test questions (load_pope part="val").
Every stage is resumable (Drive) and pushes its paper artifacts to GitHub when done.
"""
from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field, replace

from .monitor import Monitor


def _show(obj):
    try:
        from IPython.display import display
        display(obj)
    except Exception:
        print(obj)


# ====================================================================== config
@dataclass
class Config:
    run_name: str = "llava15-7b_v2"
    model_id: str = "llava-hf/llava-1.5-7b-hf"
    splits: tuple = ("random", "popular", "adversarial")
    # 1. diagnosis
    n_diag_pope: int = 300
    n_caption: int = 50
    # 2. decoding (selected on POPE-adversarial *val* questions)
    n_sweep: int = 300
    taus: tuple = (0.2, 0.35, 0.5, 0.65, 0.8)
    alphas: tuple = (1.0, 2.0, 3.0)
    gammas: tuple = (0.1, 0.01)        # plausibility cut-off (code arg: beta)
    gate_on: str = "content"           # "content" (ours) or "all" (ablation)
    n_qualitative: int = 3
    # 3/5. evaluation (POPE test questions)
    n_eval: int = 500
    # 4. training
    train_dataset: str = "lmms-lab/VQAv2"
    train_split: str = "validation"
    n_train: int = 2000
    lam: float = 1.0
    lora_r: int = 16
    lora_alpha: int = 32
    train_hp: dict = field(default_factory=lambda: dict(
        epochs=1, lr=5e-5, beta=0.1, grad_accum=8, save_every=25, sync_every_min=30))

    @property
    def tag(self) -> str:
        return f"papo_lam{self.lam}".replace(".", "p")

    def quick(self) -> "Config":
        """Tiny smoke-test version (separate run directory, ~minutes)."""
        hp = dict(self.train_hp, save_every=2, sync_every_min=5)
        return replace(self, run_name=self.run_name + "_quick", n_diag_pope=20, n_caption=4,
                       n_sweep=20, taus=(0.35, 0.65), alphas=(1.0, 3.0), gammas=(0.1, 0.01),
                       n_qualitative=1, n_eval=20, n_train=40, train_hp=hp)


# ====================================================================== pipeline
class Pipeline:
    def __init__(self, cfg: Config, model, processor, run):
        assert cfg.n_eval + cfg.n_sweep <= 3000, "POPE test/val questions would overlap"
        self.cfg, self.model, self.processor, self.run = cfg, model, processor, run
        self.adapter_loaded = False
        self.mon = Monitor(f"BTS pipeline — {cfg.run_name}", run=run, stages=self.stage_labels())

    # ------------------------------------------------------------ stage registry
    def _tau_configs(self):
        return [("greedy", None), ("always", None)] + [("tgsc", t) for t in self.cfg.taus]

    @staticmethod
    def _dec_name(mode, tau):
        return f"dec_{mode}" + (f"_tau{tau}" if tau is not None else "")

    @staticmethod
    def _grid_name(a, g):
        return f"dec_grid_a{a}_g{g}"

    def _eval_modes(self, model_tag):
        return ("greedy", "always", "tgsc") if model_tag == "base" else ("greedy", "tgsc")

    @staticmethod
    def _eval_key(model_tag, split, mode):
        return f"eval_{model_tag}_{split}_{mode}"

    def stage_labels(self) -> dict:
        c = self.cfg
        st = {"diag_example": "1 진단·예시", "diag_captions": "1 진단·캡션"}
        st.update({f"diag_pope_{s}": f"1 진단·POPE {s}" for s in c.splits})
        st["diag_figures"] = "1 진단·그림"
        st.update({self._dec_name(m, t): f"2 τ {m}" + (f" {t}" if t is not None else "")
                   for m, t in self._tau_configs()})
        st.update({self._grid_name(a, g): f"2 α{a}·γ{g}" for a in c.alphas for g in c.gammas})
        st["dec_figures"] = "2 디코딩·선택"
        st["dec_qualitative"] = "2 디코딩·정성"
        for tag in ("base",):
            st.update({self._eval_key(tag, s, m): f"3 평가 {tag}·{s}·{m}"
                       for s in c.splits for m in self._eval_modes(tag)})
        st.update({"cache": "4 데이터 캐시", "pairs": "4 선호 쌍",
                   f"train_{c.tag}": "4 PAPO 학습", f"figures_{c.tag}": "4 학습 그림"})
        st.update({self._eval_key("papo", s, m): f"5 평가 papo·{s}·{m}"
                   for s in c.splits for m in self._eval_modes("papo")})
        st["eval_tables"] = "6 최종 표·그림"
        return st

    def best(self) -> dict:
        """Decoding setting selected on the validation questions (defaults before selection)."""
        s = self.run.state().get("dec_figures", {})
        return dict(tau=s.get("best_tau", 0.5), alpha=s.get("best_alpha", self.cfg.alphas[0]),
                    gamma=s.get("best_gamma", self.cfg.gammas[0]))

    def _decode_kwargs(self, mode: str, **override) -> dict:
        b = {**self.best(), **override}
        if mode == "greedy":
            return dict(track_bts=False)            # true baseline: no blind stream, no overhead
        kw = dict(alpha=b["alpha"], beta=b["gamma"])
        if mode == "tgsc":
            kw.update(tau=b["tau"], gate_on=self.cfg.gate_on)
        return kw

    def _base_ctx(self):
        """Run the *base* model even after a LoRA adapter has been attached."""
        if hasattr(self.model, "disable_adapter") and self.adapter_loaded:
            return self.model.disable_adapter()
        return contextlib.nullcontext()

    # ================================================================== 1. diagnosis
    def diagnosis(self):
        import pandas as pd
        import requests
        from PIL import Image
        from sklearn.metrics import roc_auc_score

        from . import plots
        from .decoding import generate
        from .pope import evaluate, load_pope, pope_keys
        from .runtime import resumable_map

        c, run, mon = self.cfg, self.run, self.mon
        m, p = self.model, self.processor
        with self._base_ctx():
            # A. example caption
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

            # B. BTS over generation length (content tokens)
            cap_ds = load_pope("random", n=c.n_caption, seed=1)

            def caption_fn(ex):
                r = generate(m, p, ex["image"].convert("RGB"), "Describe this image in detail.",
                             mode="greedy", max_new_tokens=96)
                return dict(text=r.text, bts=r.bts, content=r.content)

            def live(rs):
                vals = [b for r in rs for b, ci in zip(r["bts"], r.get("content", [])) if ci]
                return dict(mean_content_bts=sum(vals) / len(vals)) if vals else {}

            cap_recs = resumable_map(cap_ds, pope_keys(cap_ds), caption_fn, run.log("diag_captions"),
                                     monitor=mon, stage="diag_captions", run=run, metric_fn=live)
            run.complete("diag_captions", monitor=mon, sync=False)

            # C. POPE: does BTS predict hallucination?
            diag = {}
            for s in c.splits:
                _, recs = evaluate(m, p, load_pope(s, n=c.n_diag_pope), mode="greedy", run=run,
                                   monitor=mon, name=f"diag_pope_{s}", max_new_tokens=3)
                diag[s] = recs
                run.complete(f"diag_pope_{s}", monitor=mon)

        # figures / tables (always regenerated from the logs)
        rows, curves = [], {}
        for s, recs in diag.items():
            recs = [r for r in recs if r.get("bts0") is not None]
            y = [int(r["pred"] != r["label"]) for r in recs]
            fp = [int(r["pred"] == "yes" and r["label"] == "no") for r in recs]
            sc = [r["bts0"] for r in recs]
            curves[s] = (y, sc)
            auc = lambda t: roc_auc_score(t, sc) if 0 < sum(t) < len(t) else float("nan")
            rows.append(dict(split=s, n=len(y), error_rate=sum(y) / len(y), auroc=auc(y),
                             fp_rate=sum(fp) / len(fp), auroc_fp=auc(fp)))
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

    # ================================================================== 2. decoding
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
            # (a) tau sweep at the default alpha, gamma
            tau_rows = []
            for mode, t in self._tau_configs():
                kw = self._decode_kwargs(mode, tau=t if t is not None else 0.5, alpha=a0, gamma=g0)
                name = self._dec_name(mode, t)
                res, _ = evaluate(m, p, val_ds, mode=mode, run=run, monitor=mon, name=name, **kw)
                tau_rows.append(dict(mode=mode, tau=t, alpha=a0, gamma=g0, **res))
                run.complete(name, monitor=mon, sync=False)
            tau_df = pd.DataFrame(tau_rows)
            tg = tau_df[tau_df["mode"] == "tgsc"].sort_values(["f1", "gate_rate"], ascending=[False, True])
            best_tau = float(tg.iloc[0]["tau"])

            # (b) alpha x gamma grid at the selected tau
            grid_rows = []
            for a in c.alphas:
                for g in c.gammas:
                    name = self._grid_name(a, g)
                    res, _ = evaluate(m, p, val_ds, mode="tgsc", run=run, monitor=mon, name=name,
                                      **self._decode_kwargs("tgsc", tau=best_tau, alpha=a, gamma=g))
                    grid_rows.append(dict(mode="tgsc", tau=best_tau, alpha=a, gamma=g, **res))
                    run.complete(name, monitor=mon, sync=False)
            grid_df = pd.DataFrame(grid_rows)
            bg = grid_df.sort_values(["f1", "gate_rate"], ascending=[False, True]).iloc[0]
            best = dict(best_tau=best_tau, best_alpha=float(bg["alpha"]), best_gamma=float(bg["gamma"]))

        cols = ["mode", "tau", "alpha", "gamma", "accuracy", "f1", "yes_ratio", "fp", "fn",
                "gate_rate", "latency_ms"]
        _show(tau_df[cols])
        _show(grid_df[cols])
        run.save_table(tau_df[cols], "dec_tau_sweep", stage="dec_figures", paper="Table 5", index=False,
                       caption="Gate threshold tau on POPE-adversarial validation questions.")
        run.save_table(grid_df[cols], "dec_alpha_gamma", stage="dec_figures", paper="Table A2", index=False,
                       caption="Contrast strength alpha and plausibility gamma at the selected tau (validation).")
        run.save_fig(plots.tau_sensitivity(tau_df), "dec_tau_sensitivity", stage="dec_figures",
                     paper="Figure 4", caption="Sensitivity of TGSC to the gate threshold tau (validation).")
        run.complete("dec_figures", monitor=mon, **best)
        print("selected on validation:", best)

        # (c) qualitative examples with the selected setting
        if not run.is_done("dec_qualitative"):
            q = "Describe this image in detail."
            qual_ds = load_pope("adversarial", n=c.n_qualitative, seed=7)
            mon.start("dec_qualitative", total=len(qual_ds) * 3)
            out = []
            with self._base_ctx():
                for i in range(len(qual_ds)):
                    img = qual_ds[i]["image"].convert("RGB")
                    texts = {}
                    for mode in ("greedy", "always", "tgsc"):
                        r = generate(m, p, img, q, mode=mode, max_new_tokens=80, **self._decode_kwargs(mode))
                        texts[mode] = r.text
                        mon.update(1)
                    out.append(texts)
                    run.save_fig(plots.qualitative(img, texts, q), f"dec_qualitative_{i}",
                                 stage="dec_qualitative", paper="Figure 5",
                                 caption="Greedy vs. always-on contrastive vs. TGSC decoding.")
            mon.finish()
            run.save_json(out, "dec_qualitative")
            run.complete("dec_qualitative", monitor=mon)
        return tau_df, grid_df

    # ================================================================== 3/5. evaluation
    def evaluate(self, model_tag: str = "base"):
        """POPE test questions x decoding modes for 'base' or 'papo'. Returns result rows."""
        from .pope import evaluate, load_pope

        c, run, mon = self.cfg, self.run, self.mon
        if model_tag == "papo" and not self.attach_adapter():
            print("⚠️ PAPO adapter가 없습니다 — train()을 먼저 실행하세요.")
            return []
        ctx = self._base_ctx() if model_tag == "base" else contextlib.nullcontext()
        rows = []
        with ctx:
            for s in c.splits:
                ds = load_pope(s, n=c.n_eval, part="test")
                for mode in self._eval_modes(model_tag):
                    k = self._eval_key(model_tag, s, mode)
                    res, _ = evaluate(self.model, self.processor, ds, mode=mode, run=run, monitor=mon,
                                      name=k, **self._decode_kwargs(mode))
                    rows.append(dict(model=model_tag, split=s, mode=mode, **res))
                    run.complete(k, monitor=mon)
        return rows

    # ================================================================== 4. training
    def attach_adapter(self) -> bool:
        """Load the trained PAPO adapter onto the model (once)."""
        if self.adapter_loaded:
            return True
        path = self.run.path(f"adapter_{self.cfg.tag}")
        if not path.exists():
            return False
        from peft import PeftModel
        self.model = PeftModel.from_pretrained(self.model, str(path)).eval()
        self.adapter_loaded = True
        return True

    def train(self):
        import pandas as pd
        from datasets import load_dataset

        from . import plots
        from .papo import SHORT_ANSWER, add_lora, build_pairs, cache_samples, train_papo

        c, run, mon = self.cfg, self.run, self.mon
        tag = c.tag
        if run.is_done(f"train_{tag}"):
            print(f"✅ PAPO 학습 완료됨 ({tag}) — adapter를 불러옵니다.")
            self.attach_adapter()
        else:
            if self.adapter_loaded:
                raise RuntimeError("다른 adapter가 이미 붙어 있습니다. 런타임을 다시 시작하세요.")

            def train_iter():
                ds = load_dataset(c.train_dataset, split=c.train_split, streaming=True)
                first = True
                for ex in ds:
                    if first:
                        print("training data columns:", list(ex.keys()))
                        first = False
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
                raise RuntimeError(f"선호 쌍이 0개입니다 (통계: {stats}). blind 응답 필터(papo.classify_blind)나 "
                                   "학습 데이터를 확인하세요.")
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
                       stage=f"train_{tag}", lam=c.lam, **hp)
            self.model.save_pretrained(run.path(f"adapter_{tag}"))
            self.adapter_loaded = True
            run.complete(f"train_{tag}", monitor=mon, lam=c.lam, **hp)

        hist = sorted(run.log(f"{tag}_history", key="step").records(), key=lambda r: r["step"])
        if hist:
            run.save_fig(plots.training_curves(hist), f"train_curves_{tag}", stage=f"figures_{tag}",
                         paper="Figure A1",
                         caption=f"PAPO training curves (lambda={c.lam}): loss, margin, mean BTS weight.")
        run.complete(f"figures_{tag}", monitor=mon)

    # ================================================================== 6. final tables
    def final_tables(self):
        import pandas as pd

        from . import plots
        from .pope import summarize  # metrics are recomputed from the saved per-sample logs

        c, run, mon = self.cfg, self.run, self.mon
        rows = []
        for model_tag in ("base", "papo"):
            for s in c.splits:
                for mode in self._eval_modes(model_tag):
                    recs = run.log(self._eval_key(model_tag, s, mode)).records()
                    if recs:
                        rows.append(dict(model=model_tag, split=s, mode=mode, **summarize(recs)))
        if not rows:
            print("평가 결과가 없습니다.")
            return None
        df = pd.DataFrame(rows)
        names = {("base", "greedy"): "Baseline", ("base", "always"): "+ Always-on contrast",
                 ("base", "tgsc"): "+ TGSC", ("papo", "greedy"): "+ PAPO", ("papo", "tgsc"): "BTS (full)"}
        df["method"] = [names[(a, b)] for a, b in zip(df["model"], df["mode"])]
        main = df.pivot_table(index="method", columns="split", values=["accuracy", "f1"]).round(4)
        main = main.reindex([v for v in names.values() if v in main.index])
        _show(main)
        b = self.best()
        run.save_table(main, "main_pope", stage="eval_tables", paper="Table 3",
                       caption=f"POPE test results (N={c.n_eval} per split; tau={b['tau']}, "
                               f"alpha={b['alpha']}, gamma={b['gamma']} selected on validation).")
        abl = df[["method", "split", "accuracy", "f1", "yes_ratio", "fp", "fn", "gate_rate", "latency_ms"]]
        run.save_table(abl, "ablation_pope", stage="eval_tables", paper="Table 4", index=False,
                       caption="Ablation of training (PAPO) and decoding (TGSC) on POPE test questions.")
        run.save_fig(plots.ablation_bars(df[df["mode"] != "always"], "f1"), "ablation_bars",
                     stage="eval_tables", paper="Figure 6",
                     caption="Complementarity of PAPO and TGSC on POPE F1.")
        run.complete("eval_tables", monitor=mon)
        return main

    # ================================================================== all
    def run_all(self):
        self.diagnosis()
        self.decoding()
        self.evaluate("base")
        self.train()
        self.evaluate("papo")
        return self.final_tables()
