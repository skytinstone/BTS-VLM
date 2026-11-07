"""CHAIR (Rohrbach et al., 2018): object hallucination in free-form captions on COCO val2014.

Ground-truth objects of an image = its instance-annotation categories  U  the categories mentioned
in its five reference captions (as in the original CHAIR). Generated captions are parsed with the
same synonym list; an object mention not in the ground truth is a hallucination.

    CHAIR_I = hallucinated object mentions / all object mentions
    CHAIR_S = captions with >= 1 hallucinated object / all captions
    Recall  = ground-truth objects mentioned / ground-truth objects

NOTE: the synonym list below is our re-implementation of the CHAIR word lists (released with the
code); absolute numbers can differ slightly from the official script.
"""
from __future__ import annotations

import json
import random
import re
import zipfile
from pathlib import Path

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
IMG_URL = "http://images.cocodataset.org/val2014/COCO_val2014_{:012d}.jpg"
PROMPT = "Please describe this image in detail."

# category -> words / phrases (singular, lowercase)
SYNONYMS = {
    "person": "person girl boy man woman kid child lady guy gentleman adult baby toddler teenager teen "
              "player skier snowboarder surfer skateboarder rider pedestrian worker chef officer policeman "
              "spectator people human biker cyclist catcher pitcher batter umpire bride groom",
    "bicycle": "bicycle bike cycle", "car": "car automobile van minivan sedan suv taxi jeep",
    "motorcycle": "motorcycle motorbike scooter moped|motor bike",
    "airplane": "airplane plane jet aircraft airliner jetliner aeroplane",
    "bus": "bus trolley", "train": "train locomotive tram subway", "truck": "truck pickup lorry",
    "boat": "boat ship sailboat kayak canoe yacht ferry raft",
    "traffic light": "stoplight|traffic light|traffic signal|stop light",
    "fire hydrant": "hydrant|fire hydrant", "stop sign": "|stop sign", "parking meter": "|parking meter",
    "bench": "bench", "bird": "bird duck pigeon seagull gull parrot goose swan eagle owl",
    "cat": "cat kitten kitty", "dog": "dog puppy pup", "horse": "horse pony foal",
    "sheep": "sheep lamb ram", "cow": "cow cattle bull calf ox", "elephant": "elephant",
    "bear": "bear|polar bear|grizzly bear", "zebra": "zebra", "giraffe": "giraffe",
    "backpack": "backpack knapsack", "umbrella": "umbrella parasol", "handbag": "handbag purse",
    "tie": "tie necktie bowtie", "suitcase": "suitcase luggage briefcase", "frisbee": "frisbee",
    "skis": "ski", "snowboard": "snowboard",
    "sports ball": "ball football volleyball basketball|soccer ball|tennis ball|sports ball",
    "kite": "kite", "baseball bat": "bat|baseball bat", "baseball glove": "glove mitt|baseball glove",
    "skateboard": "skateboard", "surfboard": "surfboard|surf board",
    "tennis racket": "racket racquet|tennis racket", "bottle": "bottle", "wine glass": "|wine glass",
    "cup": "cup mug", "fork": "fork", "knife": "knife", "spoon": "spoon", "bowl": "bowl",
    "banana": "banana", "apple": "apple", "sandwich": "sandwich burger hamburger sub",
    "orange": "orange", "broccoli": "broccoli", "carrot": "carrot", "hot dog": "hotdog|hot dog",
    "pizza": "pizza", "donut": "donut doughnut", "cake": "cake cupcake cheesecake",
    "chair": "chair stool", "couch": "couch sofa",
    "potted plant": "houseplant|potted plant|house plant", "bed": "bed",
    "dining table": "table|dining table", "toilet": "toilet urinal", "tv": "tv television",
    "laptop": "laptop computer", "mouse": "mouse", "remote": "remote controller|remote control",
    "keyboard": "keyboard", "cell phone": "phone cellphone smartphone|cell phone|mobile phone",
    "microwave": "microwave", "oven": "oven stove", "toaster": "toaster", "sink": "sink",
    "refrigerator": "refrigerator fridge", "book": "book", "clock": "clock", "vase": "vase",
    "scissors": "scissors", "teddy bear": "teddy|teddy bear", "hair drier": "|hair drier|hair dryer|blow dryer",
    "toothbrush": "toothbrush",
}

_IRREGULAR = {"people": "person", "men": "man", "women": "woman", "children": "child", "mice": "mouse",
              "knives": "knife", "geese": "goose", "teeth": "tooth", "feet": "foot", "skis": "ski",
              "scissors": "scissors", "glasses": "glass", "buses": "bus", "calves": "calf",
              "oxen": "ox", "ponies": "pony", "puppies": "puppy", "teddies": "teddy", "kitties": "kitty"}


def singular(w: str) -> str:
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("ches", "shes", "sses", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")):
        return w[:-1]
    return w


def _build_maps():
    uni, bi = {}, {}
    for cat, spec in SYNONYMS.items():
        words, *phrases = spec.split("|")
        for w in words.split():
            uni[w] = cat
        for ph in phrases:
            if ph:
                bi[tuple(ph.split())] = cat
    return uni, bi


_UNI, _BI = _build_maps()


def extract_objects(text: str) -> list[str]:
    """COCO categories mentioned in a caption (in order, may repeat)."""
    words = [singular(w) for w in re.findall(r"[a-z]+", text.lower())]
    out, i = [], 0
    while i < len(words):
        if i + 1 < len(words) and (words[i], words[i + 1]) in _BI:
            out.append(_BI[(words[i], words[i + 1])])
            i += 2
            continue
        if words[i] in _UNI:
            out.append(_UNI[words[i]])
        i += 1
    return out


def chair_record(caption: str, gt: set) -> dict:
    mentioned = extract_objects(caption)
    uniq = sorted(set(mentioned))
    halluc = sorted(set(m for m in uniq if m not in gt))
    return dict(mentioned=uniq, hallucinated=halluc, n_gt=len(gt),
                n_covered=len(set(uniq) & gt), n_words=len(caption.split()))


def chair_metrics(records) -> dict:
    n_ment = sum(len(r["mentioned"]) for r in records)
    n_hal = sum(len(r["hallucinated"]) for r in records)
    n_gt = sum(r["n_gt"] for r in records)
    n = max(len(records), 1)
    return dict(chair_s=sum(bool(r["hallucinated"]) for r in records) / n,
                chair_i=n_hal / n_ment if n_ment else 0.0,
                recall=sum(r["n_covered"] for r in records) / n_gt if n_gt else 0.0,
                avg_words=sum(r["n_words"] for r in records) / n,
                gate_rate=sum(r.get("gate_rate", 0) for r in records) / n,
                latency_ms=1000 * sum(r.get("latency_s", 0) for r in records) / n, n=len(records))


# ---------------------------------------------------------------- data
def load_coco_val2014(data_dir) -> dict:
    """{image_id: sorted list of ground-truth categories}; cached as JSON in data_dir."""
    import requests

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "chair_gt_val2014.json"
    if cache.exists():
        return {int(k): v for k, v in json.loads(cache.read_text()).items()}
    zpath = data_dir / "annotations_trainval2014.zip"
    if not zpath.exists():
        print("downloading COCO 2014 annotations (~240 MB) ...")
        with requests.get(ANN_URL, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = zpath.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        inst = json.loads(z.read("annotations/instances_val2014.json"))
        caps = json.loads(z.read("annotations/captions_val2014.json"))
    cat_name = {c["id"]: c["name"] for c in inst["categories"]}
    gt = {img["id"]: set() for img in inst["images"]}
    for a in inst["annotations"]:
        gt[a["image_id"]].add(cat_name[a["category_id"]])
    for c in caps["annotations"]:
        gt.setdefault(c["image_id"], set()).update(extract_objects(c["caption"]))
    out = {k: sorted(v) for k, v in gt.items()}
    cache.write_text(json.dumps(out))
    return out


class CocoImages:
    """Indexable list of {image_id, image (PIL), gt} for a fixed random subset; images cached on disk."""

    def __init__(self, gt: dict, n: int, data_dir, seed: int = 0):
        ids = sorted(k for k, v in gt.items() if v)
        self.ids = random.Random(seed).sample(ids, min(n, len(ids)))
        self.gt = gt
        self.img_dir = Path(data_dir) / "coco_val2014"
        self.img_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.ids)

    def _fetch(self, iid):
        import requests

        path = self.img_dir / f"{iid:012d}.jpg"
        if not path.exists():
            r = requests.get(IMG_URL.format(iid), timeout=60)
            r.raise_for_status()
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)
        return path

    def prefetch(self, workers: int = 16):
        """Download every image before decoding, so download time never enters the latency numbers."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(self._fetch, self.ids))

    def __getitem__(self, i):
        from PIL import Image

        iid = self.ids[i]
        return dict(image_id=iid, image=Image.open(self._fetch(iid)).convert("RGB"), gt=set(self.gt[iid]))


def evaluate_chair(model, processor, images: CocoImages, mode: str = "greedy", run=None, monitor=None,
                   name: str | None = None, label: str | None = None, max_new_tokens: int = 512,
                   batch_size: int = 8, **decode_kwargs):
    """Caption every image and score with CHAIR (resumable per image). Returns (metrics, records)."""
    from .decoding import generate_batch
    from .runtime import JsonlLog, resumable_map

    name = name or f"chair_{mode}"
    log = run.log(name) if run is not None else JsonlLog(None)

    def batch_fn(exs, keys):
        rs = generate_batch(model, processor, [e["image"] for e in exs], [PROMPT] * len(exs), mode=mode,
                            max_new_tokens=max_new_tokens, keys=keys, **decode_kwargs)
        return [dict(caption=r.text, gate_rate=sum(r.gated) / max(len(r.gated), 1),
                     n_tokens=len(r.token_ids), **chair_record(r.text, e["gt"]))
                for e, r in zip(exs, rs)]

    def live(recs):
        m = chair_metrics(recs)
        return dict(chair_s=m["chair_s"], chair_i=m["chair_i"], recall=m["recall"])

    recs = resumable_map(images, [str(i) for i in images.ids], None, log, monitor=monitor, stage=name,
                         label=label or name, run=run, metric_fn=live, batch_fn=batch_fn,
                         batch_size=batch_size)
    m = chair_metrics(recs)
    if run is not None:
        run.save_json(m, name)
    return m, recs
