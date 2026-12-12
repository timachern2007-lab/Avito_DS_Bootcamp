import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

VERTICALS = ["Goods", "Transport", "Realty", "Services"]
VERTICAL_RU = {
    "Goods": "Товары",
    "Transport": "Транспорт",
    "Realty": "Недвижимость",
    "Services": "Услуги",
}
VERTICAL_WEIGHTS = {
    "Transport": 1.0,
    "Goods": 1.0,
    "Realty": 1.3,
    "Services": 2.0,
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def detect_amp_dtype(device: torch.device, requested: str) -> torch.dtype | None:
    if requested == "fp32" or device.type == "cpu":
        return None
    target = torch.bfloat16 if requested == "bf16" else torch.float16
    try:
        with torch.amp.autocast(device_type=device.type, dtype=target):
            x = torch.randn(2, 2, device=device)
            _ = (x @ x).sum().item()
        return target
    except Exception:
        return None


def clean_span(text: str) -> str:
    """Безопасная чистка краёв спана (точку в конце сохраняем для 'тыс.' и 'руб.')."""
    return text.strip().rstrip(",?;:!").strip()


def build_dialogue_and_buyer_spans(payload_str: str) -> tuple[str, list[tuple[int, int]]]:
    msgs = json.loads(payload_str)
    parts: list[str] = []
    buyer_spans: list[tuple[int, int]] = []
    cursor = 0

    for m in msgs:
        text = str(m.get("text", "")).strip()
        if not text:
            continue
        if parts:
            parts.append("\n")
            cursor += 1
        prefix = "Продавец: " if m["side"] else "Покупатель: "
        parts.append(prefix)
        cursor += len(prefix)
        t_start = cursor
        parts.append(text)
        cursor += len(text)
        t_end = cursor
        if not m["side"]:
            buyer_spans.append((t_start, t_end))

    return "".join(parts), buyer_spans


def find_target_occurrences(
    context: str,
    buyer_spans: list[tuple[int, int]],
    target: str,
) -> list[tuple[int, int]]:
    if not target or target == "NONE":
        return []

    strict_matches: list[tuple[int, int]] = []
    loose_matches: list[tuple[int, int]] = []
    t_len = len(target)
    need_left = target[0].isalnum()
    need_right = target[-1].isalnum()

    for b_start, b_end in buyer_spans:
        seg = context[b_start:b_end]
        pos = 0
        while True:
            idx = seg.find(target, pos)
            if idx == -1:
                break
            abs_s = b_start + idx
            abs_e = abs_s + t_len
            loose_matches.append((abs_s, abs_e))

            left_ok = (not need_left) or (idx == 0) or (not seg[idx - 1].isalnum())
            right_ok = (not need_right) or (idx + t_len == len(seg)) or (not seg[idx + t_len].isalnum())
            if left_ok and right_ok:
                strict_matches.append((abs_s, abs_e))
            pos = idx + 1

    return strict_matches if strict_matches else loose_matches


def map_tokens_to_buyer_msgs(
    seq_ids: list[int | None],
    offsets: list[tuple[int, int]],
    buyer_spans: list[tuple[int, int]],
) -> list[int]:
    token_msg_id = [-1] * len(seq_ids)
    if not buyer_spans:
        return token_msg_id

    for j, sid in enumerate(seq_ids):
        if sid != 1:
            continue
        o_s, o_e = offsets[j]
        if o_e <= o_s:
            continue
        for m_idx, (b_s, b_e) in enumerate(buyer_spans):
            if o_s < b_e and o_e > b_s:
                token_msg_id[j] = m_idx
                break
            if b_s >= o_e:
                break
    return token_msg_id


def prepare_features(
    df: pd.DataFrame,
    tokenizer,
    max_length: int = 512,
    stride: int = 128,
    is_train: bool = False,
) -> tuple[list[dict], list[dict]]:
    features: list[dict] = []
    meta: list[dict] = []
    skipped_unaligned = 0

    for ex_idx, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc="Tokenizing")):
        context, buyer_spans = build_dialogue_and_buyer_spans(row.payload)
        meta.append({"context": context, "buyer_spans": buyer_spans})

        question = f"Категория: {VERTICAL_RU.get(row.vertical, row.vertical)}. Максимальная цена покупателя:"
        enc = tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )

        target = str(row.target) if is_train else "NONE"
        occurrences = find_target_occurrences(context, buyer_spans, target) if is_train else []
        weight = VERTICAL_WEIGHTS.get(row.vertical, 1.0)

        ex_chunks = []
        any_positive_chunk = False

        for chunk_idx in range(len(enc["input_ids"])):
            input_ids = enc["input_ids"][chunk_idx]
            attention_mask = enc["attention_mask"][chunk_idx]
            offsets = enc["offset_mapping"][chunk_idx]
            seq_ids = enc.sequence_ids(chunk_idx)

            token_msg_id = map_tokens_to_buyer_msgs(seq_ids, offsets, buyer_spans)
            valid_mask = [j == 0 or token_msg_id[j] >= 0 for j in range(len(input_ids))]

            start_pos, end_pos = 0, 0
            if is_train and target != "NONE" and occurrences:
                for abs_s, abs_e in reversed(occurrences):
                    start_tok = None
                    end_tok = None
                    for j in range(1, len(input_ids)):
                        if token_msg_id[j] < 0:
                            continue
                        o_s, o_e = offsets[j]
                        if start_tok is None and o_s <= abs_s < o_e:
                            start_tok = j
                        if o_s < abs_e <= o_e:
                            end_tok = j
                    if (
                        start_tok is not None
                        and end_tok is not None
                        and start_tok <= end_tok
                        and token_msg_id[start_tok] == token_msg_id[end_tok]
                    ):
                        start_pos, end_pos = start_tok, end_tok
                        any_positive_chunk = True
                        break

            ex_chunks.append(
                {
                    "example_idx": ex_idx,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "valid_mask": valid_mask,
                    "token_msg_id": token_msg_id,
                    "offsets": offsets,
                    "start_pos": start_pos,
                    "end_pos": end_pos,
                    "weight": weight,
                }
            )

        if is_train and target != "NONE" and not any_positive_chunk:
            skipped_unaligned += 1
            continue

        features.extend(ex_chunks)

    if is_train:
        print(f"Train chunks: {len(features)} | пропущено без точного спана у покупателя: {skipped_unaligned}")
    return features, meta


class QADataset(Dataset):
    def __init__(self, features: list[dict]):
        self.features = features

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> dict:
        return self.features[idx]


class LengthBucketBatchSampler(Sampler[list[int]]):
    def __init__(self, lengths: list[int], batch_size: int, shuffle: bool = True, mega_mult: int = 64):
        self.lengths = lengths
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.mega_size = batch_size * mega_mult

    def __iter__(self):
        n = len(self.lengths)
        if not self.shuffle:
            indices = sorted(range(n), key=lambda i: self.lengths[i])
            for i in range(0, n, self.batch_size):
                yield indices[i : i + self.batch_size]
            return

        indices = list(range(n))
        random.shuffle(indices)

        batches: list[list[int]] = []
        for i in range(0, n, self.mega_size):
            mega = indices[i : i + self.mega_size]
            mega.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(mega), self.batch_size):
                batches.append(mega[j : j + self.batch_size])

        random.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)


def make_collate_fn(pad_token_id: int, max_length: int):
    def collate_fn(batch: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        max_len = min(max_length, ((max_len + 7) // 8) * 8)

        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        valid_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        start_positions = torch.zeros(bsz, dtype=torch.long)
        end_positions = torch.zeros(bsz, dtype=torch.long)
        weights = torch.zeros(bsz, dtype=torch.float)

        for i, item in enumerate(batch):
            L = len(item["input_ids"])
            input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :L] = torch.tensor(item["attention_mask"], dtype=torch.long)
            valid_mask[i, :L] = torch.tensor(item["valid_mask"], dtype=torch.bool)
            start_positions[i] = item["start_pos"]
            end_positions[i] = item["end_pos"]
            weights[i] = item["weight"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "valid_mask": valid_mask,
            "start_positions": start_positions,
            "end_positions": end_positions,
            "weights": weights,
            "raw_items": batch,
        }

    return collate_fn


def masked_label_smoothed_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    smoothing: float,
) -> torch.Tensor:
    """Label smoothing строго по валидным токенам (не трогает замаскированные -1e9 позиции)."""
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    if smoothing <= 0.0:
        return nll
    valid_f = valid_mask.float()
    safe_lp = log_probs.masked_fill(~valid_mask, 0.0)
    smooth_loss = -(safe_lp * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp_min(1.0)
    return (1.0 - smoothing) * nll + smoothing * smooth_loss


class BuyerMaskedQAv2(nn.Module):
    def __init__(
        self,
        model_name: str,
        grad_checkpointing: bool = True,
        label_smoothing: float = 0.05,
        cls_loss_weight: float = 0.3,
    ):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        except TypeError:
            self.encoder = AutoModel.from_pretrained(model_name)

        if grad_checkpointing:
            if hasattr(self.encoder, "activation_checkpointing_enable"):
                self.encoder.activation_checkpointing_enable()
            else:
                try:
                    self.encoder.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    self.encoder.gradient_checkpointing_enable()

        hidden_size = self.encoder.config.hidden_size
        self.dropouts = nn.ModuleList([nn.Dropout(0.1 + 0.05 * i) for i in range(5)])
        self.qa_head = nn.Linear(hidden_size, 2)
        self.cls_head = nn.Linear(hidden_size, 1)
        self.label_smoothing = label_smoothing
        self.cls_loss_weight = cls_loss_weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        valid_mask: torch.Tensor,
        start_positions: torch.Tensor | None = None,
        end_positions: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state
        cls_h = h[:, 0, :]

        if self.training:
            logits = sum(self.qa_head(d(h)) for d in self.dropouts) / len(self.dropouts)
            has_price_logit = sum(self.cls_head(d(cls_h)) for d in self.dropouts) / len(self.dropouts)
        else:
            logits = self.qa_head(h)
            has_price_logit = self.cls_head(cls_h)

        logits = logits.float()
        has_price_logit = has_price_logit.squeeze(-1).float()
        start_logits, end_logits = logits.unbind(dim=-1)

        start_logits = start_logits.masked_fill(~valid_mask, -1e9)
        end_logits = end_logits.masked_fill(~valid_mask, -1e9)

        result = {
            "start_logits": start_logits,
            "end_logits": end_logits,
            "has_price_logit": has_price_logit,
        }

        if start_positions is not None and end_positions is not None:
            loss_s = masked_label_smoothed_ce(start_logits, start_positions, valid_mask, self.label_smoothing)
            loss_e = masked_label_smoothed_ce(end_logits, end_positions, valid_mask, self.label_smoothing)
            qa_loss = 0.5 * (loss_s + loss_e)

            has_price_y = (start_positions > 0).float()
            eps_cls = 0.03
            has_price_smooth = has_price_y * (1.0 - eps_cls) + 0.5 * eps_cls
            cls_loss = F.binary_cross_entropy_with_logits(has_price_logit, has_price_smooth, reduction="none")

            per_sample = qa_loss + self.cls_loss_weight * cls_loss
            if weights is not None:
                loss = (per_sample * weights).sum() / weights.sum().clamp_min(1e-6)
            else:
                loss = per_sample.mean()
            result["loss"] = loss

        return result


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    loader: DataLoader,
    meta: list[dict],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_answer_tokens: int = 20,
    top_k: int = 20,
    save_top_n: int = 3,
) -> tuple[list[str], np.ndarray, np.ndarray, list[str]]:
    """
    Возвращает:
      - best_pred: лучший спан (или 'NONE')
      - qa_diffs: сырой logit_diff = logP(span) - logP(NONE)
      - cls_logits: сырой логит бинарной головы has_price на чанке с лучшим спаном (или max по чанкам)
      - top_candidates_json: JSON со списком топ-3 кандидатов [[span, qa_diff], ...] для ансамбля
    """
    model.eval()
    n_examples = len(meta)
    ex_candidates: list[dict[str, float]] = [dict() for _ in range(n_examples)]
    ex_max_cls = [-1e9] * n_examples

    for step, batch in enumerate(tqdm(loader, desc="Inference", leave=False), 1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        valid_mask = batch["valid_mask"].to(device)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype if amp_dtype is not None else torch.float32,
            enabled=amp_dtype is not None,
        ):
            out = model(input_ids=input_ids, attention_mask=attention_mask, valid_mask=valid_mask)

        log_ps_batch = F.log_softmax(out["start_logits"], dim=-1).cpu().numpy()
        log_pe_batch = F.log_softmax(out["end_logits"], dim=-1).cpu().numpy()
        cls_batch = out["has_price_logit"].cpu().numpy()

        for i, item in enumerate(batch["raw_items"]):
            ex_idx = item["example_idx"]
            L = len(item["input_ids"])
            token_msg_id = item["token_msg_id"]
            offsets = item["offsets"]

            cls_val = float(cls_batch[i])
            if cls_val > ex_max_cls[ex_idx]:
                ex_max_cls[ex_idx] = cls_val

            buyer_indices = [j for j in range(1, L) if token_msg_id[j] >= 0]
            if not buyer_indices:
                continue

            log_ps = log_ps_batch[i, :L]
            log_pe = log_pe_batch[i, :L]
            null_logp = float(log_ps[0] + log_pe[0])

            b_idx_arr = np.array(buyer_indices, dtype=np.int32)
            s_scores = log_ps[b_idx_arr]
            e_scores = log_pe[b_idx_arr]

            k = min(top_k, len(b_idx_arr))
            top_s = b_idx_arr[np.argpartition(s_scores, -k)[-k:]]
            top_e = b_idx_arr[np.argpartition(e_scores, -k)[-k:]]

            context = meta[ex_idx]["context"]
            buyer_spans = meta[ex_idx]["buyer_spans"]

            cand_map = ex_candidates[ex_idx]
            for s in top_s:
                s_i = int(s)
                m_idx = token_msg_id[s_i]
                for e in top_e:
                    e_i = int(e)
                    if e_i < s_i or (e_i - s_i + 1) > max_answer_tokens:
                        continue
                    if token_msg_id[e_i] != m_idx:
                        continue

                    diff = float(log_ps[s_i] + log_pe[e_i]) - null_logp
                    b_start, b_end = buyer_spans[m_idx]
                    c_start = max(int(offsets[s_i][0]), b_start)
                    c_end = min(int(offsets[e_i][1]), b_end)
                    if c_start >= c_end:
                        continue

                    span_text = clean_span(context[c_start:c_end])
                    if not span_text:
                        continue

                    prev = cand_map.get(span_text)
                    if prev is None or diff > prev:
                        cand_map[span_text] = diff

        if step % 100 == 0 and device.type == "mps":
            torch.mps.empty_cache()

    best_pred: list[str] = []
    qa_diffs = np.full(n_examples, -30.0, dtype=float)
    cls_logits = np.array([v if v > -1e8 else -30.0 for v in ex_max_cls], dtype=float)
    top_json: list[str] = []

    for i in range(n_examples):
        if not ex_candidates[i]:
            best_pred.append("NONE")
            top_json.append("[]")
            continue
        ranked = sorted(ex_candidates[i].items(), key=lambda kv: kv[1], reverse=True)[:save_top_n]
        best_pred.append(ranked[0][0])
        qa_diffs[i] = ranked[0][1]
        top_json.append(json.dumps([[s, round(d, 4)] for s, d in ranked], ensure_ascii=False))

    return best_pred, qa_diffs, cls_logits, top_json


def combined_probs(qa_diffs: np.ndarray, cls_logits: np.ndarray, beta: float) -> np.ndarray:
    z = np.clip(qa_diffs + beta * cls_logits, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_detailed_metrics(df: pd.DataFrame, preds: list[str] | np.ndarray) -> dict:
    preds_arr = np.array(preds, dtype=object)
    res = {}
    for v in VERTICALS:
        mask = (df["vertical"] == v).values
        y_true = df.loc[mask, "target"].values
        y_pred = preds_arr[mask]

        has_p = y_pred != "NONE"
        has_t = y_true != "NONE"
        exact = has_p & has_t & (y_pred == y_true)
        wrong_span = has_p & has_t & (y_pred != y_true)
        fp = has_p & (~has_t)
        fn = (~has_p) & has_t

        C = int(exact.sum())
        P = int(has_p.sum())
        T = int(has_t.sum())
        f1 = (2 * C) / (P + T) if (P + T) > 0 else 0.0

        res[v] = {
            "f1": round(f1, 4),
            "C": C,
            "P": P,
            "T": T,
            "wrong_span": int(wrong_span.sum()),
            "fp": int(fp.sum()),
            "fn": int(fn.sum()),
        }

    res["macro_f1"] = round(float(np.mean([res[v]["f1"] for v in VERTICALS])), 4)
    return res


def fit_beta_and_global_threshold(
    df_val: pd.DataFrame,
    raw_preds: list[str],
    qa_diffs: np.ndarray,
    cls_logits: np.ndarray,
) -> tuple[float, float, float]:
    preds_arr = np.array(raw_preds, dtype=object)
    best = (-1.0, 0.0, 0.5)
    for beta in [0.0, 0.25, 0.5, 0.75, 1.0]:
        probs = combined_probs(qa_diffs, cls_logits, beta)
        for th in np.linspace(0.15, 0.85, 71):
            cur = np.where((preds_arr != "NONE") & (probs >= th), preds_arr, "NONE")
            m = compute_detailed_metrics(df_val, cur)
            if m["macro_f1"] > best[0]:
                best = (m["macro_f1"], beta, float(round(th, 3)))
    return best[1], best[2], best[0]


def fit_vertical_thresholds(
    df_val: pd.DataFrame,
    raw_preds: list[str],
    probs: np.ndarray,
) -> tuple[dict[str, float], float]:
    preds_arr = np.array(raw_preds, dtype=object)
    th_map = {}
    f1s = []
    for v in VERTICALS:
        mask = (df_val["vertical"] == v).values
        y_true = df_val.loc[mask, "target"].values
        p_v = preds_arr[mask]
        s_v = probs[mask]

        best_f1, best_th = -1.0, 0.5
        for th in np.linspace(0.15, 0.85, 71):
            cur = np.where((p_v != "NONE") & (s_v >= th), p_v, "NONE")
            has_p = cur != "NONE"
            has_t = y_true != "NONE"
            C = int((has_p & has_t & (cur == y_true)).sum())
            P, T = int(has_p.sum()), int(has_t.sum())
            f1 = (2 * C) / (P + T) if (P + T) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_th = f1, float(th)
        th_map[v] = round(best_th, 3)
        f1s.append(best_f1)
    return th_map, float(np.mean(f1s))


def print_metrics_table(title: str, metrics: dict) -> None:
    print(f"\n=== {title} (Macro-F1: {metrics['macro_f1']:.4f}) ===")
    print(f"{'Vertical':<12} {'F1':>7} {'C':>6} {'P':>6} {'T':>6} {'WrongSpan':>10} {'FP':>6} {'FN':>6}")
    for v in VERTICALS:
        m = metrics[v]
        print(
            f"{v:<12} {m['f1']:>7.4f} {m['C']:>6} {m['P']:>6} {m['T']:>6} "
            f"{m['wrong_span']:>10} {m['fp']:>6} {m['fn']:>6}"
        )


def save_submission(chat_ids: pd.Series, preds: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [str(p).strip() if (pd.notna(p) and str(p).strip()) else "NONE" for p in preds]
    sub = pd.DataFrame({"chat_id": chat_ids.astype(str), "target_price": cleaned})

    assert len(sub) == len(chat_ids), "Несовпадение числа строк"
    assert sub["chat_id"].nunique() == len(chat_ids), "Дубликаты chat_id"
    assert (sub["target_price"] == "").sum() == 0, "Пустые значения в target_price"
    assert sub["target_price"].isna().sum() == 0, "NaN в target_price"

    sub.to_csv(path, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    print(f"Сабмит сохранён в {path} ({len(sub)} строк, не-NONE: {(sub['target_price'] != 'NONE').sum()})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ai-forever/ruBert-large")
    parser.add_argument("--run-name", default="rubert_large")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--cls-loss-weight", type=float, default=0.3)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    amp_dtype = detect_amp_dtype(device, args.dtype)

    model_dir = ROOT_DIR / "models" / args.run_name
    model_dir.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = model_dir / "best_model.pt"

    print(
        f"Run: {args.run_name} | Device: {device} | AMP: {amp_dtype or 'fp32'} | "
        f"LS: {args.label_smoothing} | CLS_w: {args.cls_loss_weight} | Model: {args.model}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    collate_fn = make_collate_fn(tokenizer.pad_token_id, args.max_length)

    train_df = pd.read_csv(DATA_DIR / "train.csv", dtype={"chat_id": str}, keep_default_na=False)
    val_df = pd.read_csv(DATA_DIR / "val.csv", dtype={"chat_id": str}, keep_default_na=False)
    test_df = pd.read_csv(DATA_DIR / "test.csv", dtype={"chat_id": str}, keep_default_na=False)

    val_feats, val_meta = prepare_features(val_df, tokenizer, args.max_length, args.stride, is_train=False)
    val_sampler = LengthBucketBatchSampler([len(x["input_ids"]) for x in val_feats], args.eval_batch_size, shuffle=False)
    val_loader = DataLoader(QADataset(val_feats), batch_sampler=val_sampler, collate_fn=collate_fn)

    model = BuyerMaskedQAv2(
        args.model,
        grad_checkpointing=(not args.no_grad_ckpt),
        label_smoothing=args.label_smoothing,
        cls_loss_weight=args.cls_loss_weight,
    ).to(device)

    if not args.eval_only:
        train_feats, _ = prepare_features(train_df, tokenizer, args.max_length, args.stride, is_train=True)
        train_sampler = LengthBucketBatchSampler(
            [len(x["input_ids"]) for x in train_feats],
            args.batch_size,
            shuffle=True,
        )
        train_loader = DataLoader(QADataset(train_feats), batch_sampler=train_sampler, collate_fn=collate_fn)

        no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
        param_groups = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": args.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
        steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = int(total_steps * args.warmup_ratio)
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

        best_val_f1 = -1.0

        for epoch in range(1, args.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0

            pbar = tqdm(enumerate(train_loader, 1), total=len(train_loader), desc=f"Epoch {epoch}/{args.epochs}")
            for step, batch in pbar:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                valid_mask = batch["valid_mask"].to(device)
                start_positions = batch["start_positions"].to(device)
                end_positions = batch["end_positions"].to(device)
                weights = batch["weights"].to(device)

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    enabled=amp_dtype is not None,
                ):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        valid_mask=valid_mask,
                        start_positions=start_positions,
                        end_positions=end_positions,
                        weights=weights,
                    )
                    loss = out["loss"] / args.grad_accum

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                running_loss += out["loss"].item()

                if step % args.grad_accum == 0 or step == len(train_loader):
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                if step % 100 == 0 and device.type == "mps":
                    torch.mps.empty_cache()

                if step % 50 == 0 or step == len(train_loader):
                    pbar.set_postfix(
                        loss=f"{running_loss / step:.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                    )

            if device.type == "mps":
                torch.mps.empty_cache()

            val_raw, val_qa, val_cls, _ = predict_dataset(model, val_loader, val_meta, device, amp_dtype)
            probs_0 = combined_probs(val_qa, val_cls, beta=0.0)
            preds_05 = [p if (p != "NONE" and s >= 0.5) else "NONE" for p, s in zip(val_raw, probs_0)]
            m_05 = compute_detailed_metrics(val_df, preds_05)
            best_beta, glob_th, glob_f1 = fit_beta_and_global_threshold(val_df, val_raw, val_qa, val_cls)

            print(
                f"\n[Epoch {epoch}] train_loss={running_loss / len(train_loader):.4f} | "
                f"val_F1@0.5={m_05['macro_f1']:.4f} | val_F1@glob(beta={best_beta}, th={glob_th})={glob_f1:.4f}"
            )
            print_metrics_table(f"Epoch {epoch} VAL (th=0.5, beta=0)", m_05)

            if glob_f1 > best_val_f1:
                best_val_f1 = glob_f1
                torch.save(model.state_dict(), best_ckpt_path)
                print(f"--> Сохранён новый лучший чекпоинт: {best_ckpt_path} (Macro-F1={best_val_f1:.4f})")

            if device.type == "mps":
                torch.mps.empty_cache()

    print(f"\nЗагрузка лучшего чекпоинта: {best_ckpt_path}")
    model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))

    val_raw, val_qa, val_cls, val_top = predict_dataset(model, val_loader, val_meta, device, amp_dtype)
    best_beta, glob_th, glob_f1 = fit_beta_and_global_threshold(val_df, val_raw, val_qa, val_cls)
    val_probs = combined_probs(val_qa, val_cls, best_beta)
    vert_th, vert_f1 = fit_vertical_thresholds(val_df, val_raw, val_probs)

    val_pred_glob = [p if (p != "NONE" and s >= glob_th) else "NONE" for p, s in zip(val_raw, val_probs)]
    val_pred_vert = [p if (p != "NONE" and s >= vert_th[v]) else "NONE" for p, s, v in zip(val_raw, val_probs, val_df["vertical"])]

    print(f"\nЛучший beta={best_beta} | Глобальный порог={glob_th} (Macro-F1={glob_f1:.4f})")
    print_metrics_table("BEST VAL (глобальный порог)", compute_detailed_metrics(val_df, val_pred_glob))

    print(f"\nПороги по вертикалям: {vert_th} (Macro-F1={vert_f1:.4f})")
    print_metrics_table("BEST VAL (пороги по вертикалям)", compute_detailed_metrics(val_df, val_pred_vert))

    oof = val_df[["chat_id", "vertical", "target"]].copy()
    oof["raw_pred"] = val_raw
    oof["qa_diff"] = val_qa
    oof["cls_logit"] = val_cls
    oof["score"] = val_probs
    oof["top3"] = val_top
    oof["pred_global_th"] = val_pred_glob
    oof["pred_vert_th"] = val_pred_vert
    oof.to_csv(OUTPUT_DIR / f"oof_{args.run_name}.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

    test_feats, test_meta = prepare_features(test_df, tokenizer, args.max_length, args.stride, is_train=False)
    test_sampler = LengthBucketBatchSampler([len(x["input_ids"]) for x in test_feats], args.eval_batch_size, shuffle=False)
    test_loader = DataLoader(QADataset(test_feats), batch_sampler=test_sampler, collate_fn=collate_fn)
    test_raw, test_qa, test_cls, test_top = predict_dataset(model, test_loader, test_meta, device, amp_dtype)
    test_probs = combined_probs(test_qa, test_cls, best_beta)

    test_raw_df = test_df[["chat_id", "vertical"]].copy()
    test_raw_df["raw_pred"] = test_raw
    test_raw_df["qa_diff"] = test_qa
    test_raw_df["cls_logit"] = test_cls
    test_raw_df["score"] = test_probs
    test_raw_df["top3"] = test_top
    test_raw_df.to_csv(OUTPUT_DIR / f"test_{args.run_name}_raw.csv", index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

    test_pred_glob = [p if (p != "NONE" and s >= glob_th) else "NONE" for p, s in zip(test_raw, test_probs)]
    test_pred_vert = [p if (p != "NONE" and s >= vert_th[v]) else "NONE" for p, s, v in zip(test_raw, test_probs, test_df["vertical"])]

    save_submission(test_df["chat_id"], test_pred_glob, OUTPUT_DIR / f"answer_{args.run_name}_glob.csv")
    save_submission(test_df["chat_id"], test_pred_vert, OUTPUT_DIR / f"answer_{args.run_name}_vert.csv")


if __name__ == "__main__":
    main()