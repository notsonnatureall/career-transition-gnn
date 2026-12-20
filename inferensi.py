"""Inferensi model GraphSAGE proyek (sama persis dengan Notebook_Gabungan_Final.ipynb).

Membangun ulang graf train + fitur simpul dari CSV, memuat bobot model, lalu menghitung skor
semua pasangan okupasi asal -> tujuan sekali saja.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.transforms as T
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from torch_geometric.data import HeteroData
from torch_geometric.nn import SAGEConv, to_hetero

ROOT = Path(__file__).resolve().parent.parent
FILE_TRANSISI = ROOT / "transisi (1).csv"
FILE_OKUPASI = ROOT / "okupasi_skill (1).csv"
MODEL_FILE = ROOT / "08_graphsage_step" / "outputs_gabungan" / "model_graphsage.pt"
SEED = 42
TRANSITION = ("occupation", "transition_to", "occupation")
REV_TRANSITION = ("occupation", "rev_transition_to", "occupation")


class Encoder(nn.Module):
    def __init__(self, hidden_dim, num_layers):
        super().__init__()
        self.convs = nn.ModuleList([SAGEConv((-1, -1), hidden_dim) for _ in range(num_layers)])

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = x.relu()
        return F.normalize(x, dim=-1)


class CareerGraphSAGE(nn.Module):
    def __init__(self, metadata, hidden_dim=128, num_layers=2):
        super().__init__()
        self.encoder = to_hetero(Encoder(hidden_dim, num_layers), metadata, aggr="sum")
        self.src_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dst_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dst_bias = nn.Linear(hidden_dim, 1)

    def forward(self, x_dict, edge_index_dict):
        z = self.encoder(x_dict, edge_index_dict)["occupation"]
        return self.src_proj(z) @ self.dst_proj(z).T + self.dst_bias(z).T


def _pecah(teks):
    return [] if teks == "" else teks.split("; ")


def _tfidf_svd(texts, dim):
    tfidf = TfidfVectorizer(sublinear_tf=True).fit_transform(texts)
    return TruncatedSVD(dim, random_state=SEED).fit_transform(tfidf)


def _edges(src, dst, src_index, dst_index):
    return torch.tensor(np.stack([src_index.get_indexer(src), dst_index.get_indexer(dst)]))


class Rekomender:
    def __init__(self):
        torch.manual_seed(SEED)
        transisi = pd.read_csv(FILE_TRANSISI, dtype={"okupasi_asal": str, "okupasi_tujuan": str})
        skill = pd.read_csv(FILE_OKUPASI, dtype={"okupasi": str})
        skill = skill.dropna(subset=["label"]).reset_index(drop=True)
        skill["skill_optional"] = skill["skill_optional"].fillna("")
        df = transisi.drop(columns=["label_asal", "label_tujuan"])
        df = df.merge(skill.add_suffix("_asal"), on="okupasi_asal").merge(skill.add_suffix("_tujuan"), on="okupasi_tujuan")
        skill["list_essential"] = skill["skill_essential"].apply(_pecah)
        skill["list_optional"] = skill["skill_optional"].apply(_pecah)

        self.occ_codes = pd.Index(skill.okupasi)
        self.labels = skill.label.tolist()
        skill_long = pd.concat([
            skill[["okupasi", "list_essential"]].set_axis(["okupasi", "skill"], axis=1).assign(jenis="essential"),
            skill[["okupasi", "list_optional"]].set_axis(["okupasi", "skill"], axis=1).assign(jenis="optional"),
        ]).explode("skill").dropna().drop_duplicates(["okupasi", "skill"])
        skill_names = pd.Index(sorted(skill_long.skill.unique()))

        skill_text = (skill.skill_essential + "; " + skill.skill_optional).str.replace(";", " ")
        isco = skill.okupasi.str[:4]
        occ_x = np.hstack([
            _tfidf_svd(skill_text, 64),
            pd.get_dummies(isco.str[:1]).values,
            pd.get_dummies(isco.str[:2]).values,
            np.log1p(skill[["n_skill_essential", "n_skill_optional"]].values),
        ]).astype(np.float32)
        skill_x = _tfidf_svd(skill_names, 32).astype(np.float32)

        train = df[df.split == "train"]
        train_edges = _edges(train.okupasi_asal, train.okupasi_tujuan, self.occ_codes, self.occ_codes)
        graph = HeteroData()
        graph["occupation"].x = torch.tensor(occ_x)
        graph["skill"].x = torch.tensor(skill_x)
        for jenis in ["essential", "optional"]:
            s = skill_long[skill_long.jenis == jenis]
            graph["skill", f"requires_{jenis}", "occupation"].edge_index = _edges(s.skill, s.okupasi, skill_names, self.occ_codes)
        graph = T.ToUndirected()(graph)
        graph[TRANSITION].edge_index = train_edges
        graph[TRANSITION].edge_weight = torch.tensor(train.bobot.values).float()
        graph[REV_TRANSITION].edge_index = train_edges.flip(0)

        n = len(self.occ_codes)
        self.count = torch.zeros(n, n)
        self.count.index_put_(tuple(train_edges), torch.tensor(train.bobot.values).float(), accumulate=True)
        self.test = df[df.split == "test"]

        saved = torch.load(MODEL_FILE, weights_only=False, map_location="cpu")
        cfg = saved["config"]
        model = CareerGraphSAGE(graph.metadata(), cfg["hidden_dim"], cfg["num_layers"])
        with torch.no_grad():
            model(graph.x_dict, graph.edge_index_dict)
            model.load_state_dict(saved["state_dict"])
            model.eval()
            self.scores = model(graph.x_dict, graph.edge_index_dict)
        hist = saved["history"]
        self.best = hist.loc[hist["R@10"].idxmax()]

        self.skills_all = skill_long.groupby("okupasi").skill.apply(set)
        self.essential = skill_long[skill_long.jenis == "essential"].groupby("okupasi").skill.apply(set)
        self.optional = skill_long[skill_long.jenis == "optional"].groupby("okupasi").skill.apply(set)
        self.label_to_idx = {lab: i for i, lab in enumerate(self.labels)}

    def rekomendasi(self, label_asal, top_k=5):
        a = self.label_to_idx[label_asal]
        s = self.scores[a].clone()
        s[a] = -float("inf")
        prob = torch.softmax(s, 0)
        punya = self.skills_all.get(self.occ_codes[a], set())
        total_keluar = float(self.count[a].sum())
        rows = []
        for rank, b in enumerate(prob.topk(top_k).indices.tolist(), 1):
            butuh = self.essential.get(self.occ_codes[b], set())
            kurang = sorted(butuh - punya)
            rows.append({
                "peringkat": rank,
                "okupasi tujuan": self.labels[b],
                "kode": self.occ_codes[b],
                "skor model (%)": round(100 * float(prob[b]), 2),
                "transisi di train": int(self.count[a, b]),
                "porsi transisi nyata (%)": round(100 * float(self.count[a, b]) / total_keluar, 1) if total_keluar else 0.0,
                "skill essential dimiliki (%)": round(100 * len(butuh & punya) / max(len(butuh), 1)),
                "skill_dimiliki": sorted(butuh & punya),
                "skill_gap": kurang,
            })
        return rows

    def info_asal(self, label_asal):
        a = self.label_to_idx[label_asal]
        code = self.occ_codes[a]
        return {
            "kode": code,
            "n_essential": len(self.essential.get(code, set())),
            "n_optional": len(self.optional.get(code, set())),
            "transisi_keluar_train": int(self.count[a].sum()),
            "tujuan_unik_train": int((self.count[a] > 0).sum()),
        }

    def evaluasi_test(self):
        """MRR dan R@K pada data uji (protokol STEP), untuk memastikan model sama dengan laporan."""
        src = torch.tensor(self.occ_codes.get_indexer(self.test.okupasi_asal))
        dst = torch.tensor(self.occ_codes.get_indexer(self.test.okupasi_tujuan))
        w = torch.tensor(self.test.bobot.values).double()
        scores = self.scores.clone().fill_diagonal_(-float("inf"))
        true = scores[src, dst].unsqueeze(1)
        rank = torch.cat([(scores[src[i:i + 10000]] > true[i:i + 10000]).sum(1) + 1
                          for i in range(0, len(src), 10000)]).double()
        w = w / w.sum()
        hasil = {"MRR": float((w / rank).sum())}
        hasil.update({f"R@{k}": float((w * (rank <= k)).sum()) for k in (1, 5, 10)})
        return {k: round(100 * v, 2) for k, v in hasil.items()}
