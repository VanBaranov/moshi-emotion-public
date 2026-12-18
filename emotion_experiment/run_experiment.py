#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Эксперимент: зависит ли ответ Moshi от эмоциональной окраски входной речи (RAVDESS).

Схема: 1 входная реплика (RAVDESS) -> 1 ответ Moshi. Лексика фиксирована (одна из двух фраз
RAVDESS), меняются актёр и эмоция. Каждое испытание начинается со СБРОСА всех состояний модели
(`mimi.reset_streaming()`, `lm_gen.reset_streaming()`) и повторной инициализации генераторов
случайных чисел, либо (режим `--isolation process`) в новом процессе с полной перезагрузкой весов.

Подкоманды
    plan      без GPU: собрать сетку стимулов, проверить её полноту, записать stimuli.csv
    selftest  проверить независимость испытаний (reset vs. повтор vs. свежий процесс)
    run       провести эксперимент
    worker    служебная: одно испытание в отдельном процессе (используется `--isolation process`)

Что логируется для КАЖДОГО испытания (trials.jsonl, по одной JSON-записи на строку):
    - параметры стимула (файл, sha256, актёр, пол, фраза, эмоция, интенсивность, повтор записи,
      длительность, RMS/peak в dBFS), параметры подготовки входа (lead/tail, обрезка тишины);
    - seed и параметры сэмплирования модели;
    - временную шкалу текстовых токенов Moshi (inner monologue) с окнами pre/during/post;
    - полный текст ответа и по окнам, WAV ответа, уровень выходного аудио по кадрам;
    - непрерывные наблюдаемые: на каждом шаге вероятность паддинга/маркера слова и энтропия распределения
      текстовых токенов. Это вероятности модели, а не выборка: они убирают шум последнего броска, но зависят
      от уже СЭМПЛИРОВАННОЙ истории модели, поэтому между seed различаются. Чтение, полностью свободное от
      сэмплирования, даёт `--greedy` (argmax-декодирование);
    - производные метрики и тайминги.

Временная шкала (важно для интерпретации). Кадр кодека Mimi = 80 мс (1920 отсчётов при 24 кГц).
Выходной кадр j соответствует интервалу [j*80, (j+1)*80) мс общей шкалы. Решение о текстовом
токене кадра j принимается после того, как модель услышала вход ровно до момента j*80 мс
(первый кадр подаётся дважды, как в официальном `moshi.run_inference`). Поэтому:
    pre    : j*80 мс <= начало речи (модель ещё ничего не слышала от стимула),
    during : начало речи < j*80 мс < конец речи,
    post   : j*80 мс >= конец речи (стимул услышан целиком) - это и есть окно "ответа".
Это окна для ТЕКСТОВЫХ токенов. У акустических кодбуков задержка в 1 кадр (acoustic delay), поэтому
звук кадра j зависит от входа до (j+1)*80 мс; окна для АУДИО-метрик считаются по (j+1)*80 мс.
Инвариант дизайна: до начала речи вход - тишина, поэтому при одинаковом seed текст в окне pre и
причинно-предшествующее аудио (`audio_pre_sha256`) совпадают у ВСЕХ испытаний, включая контроль
"тишина" (проверяется автоматически, `design_check`).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime as dt
import hashlib
import importlib.metadata as importlib_metadata
import json
import logging
import math
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

# --------------------------------------------------------------------------------------
# Константы
# --------------------------------------------------------------------------------------
SR = 24000                    # частота дискретизации Mimi/Moshi
FRAME = 1920                  # отсчётов в кадре (80 мс)
FRAME_S = FRAME / SR          # 0.08 с
SCHEMA_VERSION = 1

HERE = Path(__file__).resolve().parent
DEFAULT_RAVDESS = HERE.parent / "DL" / "ravdess"

# RAVDESS: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
EMOTION_CODES = {
    "neutral": "01", "calm": "02", "happy": "03", "sad": "04",
    "angry": "05", "fearful": "06", "disgust": "07", "surprised": "08",
}
CODE_TO_EMOTION = {v: k for k, v in EMOTION_CODES.items()}
INTENSITY_CODES = {"normal": "01", "strong": "02"}
STATEMENTS = {1: "Kids are talking by the door", 2: "Dogs are sitting by the door"}
DEFAULT_EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful"]

log = logging.getLogger("emotion_probe")


# --------------------------------------------------------------------------------------
# Структуры данных
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Stimulus:
    stim_id: str
    kind: str                         # "speech" | "silence"
    path: Optional[str]               # путь относительно корня RAVDESS (для speech)
    actor: Optional[int]
    gender: Optional[str]
    statement: Optional[int]
    statement_text: Optional[str]
    emotion: str                      # для silence: "silence"
    intensity: Optional[str]
    repetition: Optional[int]
    intensity_fallback: bool = False  # True, если запрошенной интенсивности нет (neutral/strong)
    silence_ref_s: Optional[float] = None


@dataclass(frozen=True)
class Params:
    """Параметры подготовки входного сигнала (одинаковы для всех испытаний прогона)."""
    lead_s: float = 4.5               # тишина перед стимулом: калибровка `calibrate` (приветствие <= 2.24 с + запас 2 с)
    tail_s: float = 15.0              # тишина после стимула = окно наблюдения ответа
    trim: bool = True                 # обрезать собственную тишину клипа (стандартизация)
    trim_rel_db: float = 40.0         # порог: кадр "активен", если > (макс. уровень - 40 дБ)
    trim_margin_s: float = 0.05
    rms_normalize_dbfs: Optional[float] = None   # None = не нормировать громкость
    audio_active_dbfs: float = -50.0  # порог активности выходного аудио
    response_window_s: float = 6.0    # основное окно ответа после конца стимула (задано ДО анализа)
    p_window_s: float = 3.0           # окно усреднения детерминированной P(speak)
    ravdess_root: str = str(DEFAULT_RAVDESS)


@dataclass(frozen=True)
class TrialSpec:
    trial_id: str
    stimulus: Stimulus
    seed: int


@dataclass
class Prepared:
    pcm: np.ndarray                   # float32 [T], T кратно FRAME
    speech_start_s: float
    speech_end_s: float
    total_s: float
    stats: dict[str, Any]


# --------------------------------------------------------------------------------------
# Стимулы
# --------------------------------------------------------------------------------------
def parse_ravdess_name(name: str) -> dict[str, Any]:
    parts = Path(name).stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Неожиданное имя файла RAVDESS: {name}")
    modality, channel, emo, inten, stmt, rep, actor = parts
    return dict(modality=modality, channel=channel, emotion_code=emo, intensity_code=inten,
                statement=int(stmt), repetition=int(rep), actor=int(actor))


def select_stimuli(root: Path, actors: list[int], statements: list[int], emotions: list[str],
                   intensity: str, repetitions: list[int]) -> list[Stimulus]:
    """Полная перекрёстная сетка actor x statement x emotion x repetition.

    Для `intensity='strong'` у neutral нет strong-варианта: берётся normal, флаг
    `intensity_fallback=True` (в анализе нужно учитывать).
    """
    out: list[Stimulus] = []
    for actor in actors:
        for stmt in statements:
            for emo in emotions:
                for rep in repetitions:
                    eff_intensity, fallback = intensity, False
                    if emo == "neutral" and intensity == "strong":
                        eff_intensity, fallback = "normal", True
                    fname = "-".join(["03", "01", EMOTION_CODES[emo], INTENSITY_CODES[eff_intensity],
                                      f"{stmt:02d}", f"{rep:02d}", f"{actor:02d}"]) + ".wav"
                    rel = f"Actor_{actor:02d}/{fname}"
                    if not (root / rel).is_file():
                        raise FileNotFoundError(f"Нет файла стимула: {root / rel}")
                    sid = f"A{actor:02d}_S{stmt}_{emo}_I{INTENSITY_CODES[eff_intensity]}_R{rep}"
                    out.append(Stimulus(
                        stim_id=sid, kind="speech", path=rel, actor=actor,
                        gender="male" if actor % 2 == 1 else "female", statement=stmt,
                        statement_text=STATEMENTS[stmt], emotion=emo, intensity=eff_intensity,
                        repetition=rep, intensity_fallback=fallback))
    ids = [s.stim_id for s in out]
    assert len(ids) == len(set(ids)), "дубликаты стимулов"
    return out


def make_silence_stimulus(ref_s: float) -> Stimulus:
    return Stimulus(stim_id=f"SILENCE_{ref_s:.2f}s", kind="silence", path=None, actor=None,
                    gender=None, statement=None, statement_text=None, emotion="silence",
                    intensity=None, repetition=None, silence_ref_s=round(ref_s, 3))


# --------------------------------------------------------------------------------------
# Аудио
# --------------------------------------------------------------------------------------
def _read_wav_24k(path: Path) -> np.ndarray:
    import sphn
    pcm, _ = sphn.read(str(path), sample_rate=SR)   # [C, T], float32, ресемплинг в 24 кГц
    return np.ascontiguousarray(pcm[0], dtype=np.float32)


def _dbfs(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12))


def _trim_silence(x: np.ndarray, rel_db: float, margin_s: float) -> tuple[np.ndarray, float, float]:
    n = int(0.01 * SR)
    m = len(x) // n
    frames = x[: m * n].reshape(m, n).astype(np.float64)
    db = 20.0 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-10)
    active = np.where(db > db.max() - rel_db)[0]
    margin = int(margin_s * SR)
    start = max(0, int(active[0]) * n - margin)
    end = min(len(x), (int(active[-1]) + 1) * n + margin)
    return x[start:end], start / SR, end / SR


def prepare_input(stim: Stimulus, p: Params) -> Prepared:
    """[lead тишины] + [стимул] + [tail тишины], длина дополняется до целого числа кадров."""
    stats: dict[str, Any] = {}
    if stim.kind == "speech":
        path = Path(p.ravdess_root) / stim.path
        raw = _read_wav_24k(path)
        stats["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        stats["duration_raw_s"] = round(len(raw) / SR, 4)
        speech = raw
        stats["trim_start_s"], stats["trim_end_s"] = 0.0, round(len(raw) / SR, 4)
        if p.trim:
            speech, t0, t1 = _trim_silence(raw, p.trim_rel_db, p.trim_margin_s)
            stats["trim_start_s"], stats["trim_end_s"] = round(t0, 4), round(t1, 4)
        stats["rms_dbfs_raw"] = round(_dbfs(speech), 2)
        if p.rms_normalize_dbfs is not None:
            gain = 10 ** ((p.rms_normalize_dbfs - _dbfs(speech)) / 20.0)
            speech = speech * np.float32(gain)
            stats["rms_gain_applied"] = round(float(gain), 4)
        if np.max(np.abs(speech)) > 1.0:  # защита от клиппинга после нормировки
            speech = speech / np.max(np.abs(speech))
            stats["peak_renormalized"] = True
    else:
        speech = np.zeros(int(round(stim.silence_ref_s * SR)), dtype=np.float32)
        stats["duration_raw_s"] = stim.silence_ref_s

    stats["duration_s"] = round(len(speech) / SR, 4)
    stats["rms_dbfs"] = round(_dbfs(speech), 2) if np.any(speech) else None
    stats["peak_dbfs"] = round(float(20 * np.log10(np.max(np.abs(speech)) + 1e-12)), 2)

    lead = np.zeros(int(round(p.lead_s * SR)), dtype=np.float32)
    tail = np.zeros(int(round(p.tail_s * SR)), dtype=np.float32)
    pcm = np.concatenate([lead, speech.astype(np.float32), tail])
    pad = (-len(pcm)) % FRAME
    if pad:
        pcm = np.concatenate([pcm, np.zeros(pad, dtype=np.float32)])
    start_s = len(lead) / SR
    end_s = start_s + len(speech) / SR
    stats["pcm_sha256"] = hashlib.sha256(pcm.tobytes()).hexdigest()
    return Prepared(pcm=pcm, speech_start_s=start_s, speech_end_s=end_s,
                    total_s=len(pcm) / SR, stats=stats)


# --------------------------------------------------------------------------------------
# Модель
# --------------------------------------------------------------------------------------
def seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MoshiRunner:
    """Обёртка над Mimi + Moshi в режиме потокового инференса (как `moshi.server`/`run_inference`)."""

    def __init__(self, hf_repo: str, device: str = "cuda", half: bool = False, greedy: bool = False):
        import torch
        from moshi.models import LMGen, loaders
        from moshi.run_inference import get_condition_tensors

        self.torch = torch
        self.device = device
        self.hf_repo = hf_repo
        t0 = time.time()
        self.ckpt = loaders.CheckpointInfo.from_hf_repo(hf_repo)
        self.mimi = self.ckpt.get_mimi(device=device)
        self.tokenizer = self.ckpt.get_text_tokenizer()
        dtype = torch.float16 if half else torch.bfloat16
        self.lm = self.ckpt.get_moshi(device=device, dtype=dtype)
        self.dtype_name = str(dtype).replace("torch.", "")
        assert self.lm.delays[0] == 0, "ожидается нулевая задержка текстового потока"
        assert self.mimi.sample_rate == SR and int(self.mimi.sample_rate / self.mimi.frame_rate) == FRAME

        self.pad_id = self.lm.text_padding_token_id          # 3: "молчу"
        self.epad_id = self.lm.end_of_text_padding_id        # 0: маркер начала слова
        self._record = False
        self._buf: list = []
        cond = get_condition_tensors(self.ckpt.model_type, self.lm, batch_size=1, cfg_coef=1.0)
        gen_cfg = dict(self.ckpt.lm_gen_config)
        if greedy:        # argmax-декодирование: ответ - детерминированная функция входа, seed не влияет
            gen_cfg["use_sampling"] = False
        self.greedy = greedy
        self.lm_gen = LMGen(self.lm, cfg_coef=1.0, condition_tensors=cond,
                            on_text_logits_hook=self._text_logits_hook, **gen_cfg)
        self.mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)
        self.load_s = time.time() - t0
        log.info("модель загружена за %.1f с (repo=%s, dtype=%s)", self.load_s, hf_repo, self.dtype_name)

    # -- хук: детерминированные статистики распределения текстовых токенов на каждом шаге --
    def _text_logits_hook(self, logits) -> None:
        if not self._record:
            return
        torch = self.torch
        lg = logits[0, 0, 0].float()
        p = torch.softmax(lg, dim=-1)
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum()
        ps = torch.softmax(lg / self.lm_gen.temp_text, dim=-1)           # как в sample_token
        topv, topi = ps.topk(self.lm_gen.top_k_text)
        z = topv.sum()
        p_pad_s = (topv * (topi == self.pad_id)).sum() / z               # распределение, из которого
        p_epad_s = (topv * (topi == self.epad_id)).sum() / z             # реально сэмплируется токен
        self._buf.append(torch.stack([p[self.pad_id], p[self.epad_id], ent, p_pad_s, p_epad_s]))

    def sampling_params(self) -> dict[str, Any]:
        g = self.lm_gen
        return dict(use_sampling=g.use_sampling, temp_audio=g.temp, temp_text=g.temp_text,
                    top_k_audio=g.top_k, top_k_text=g.top_k_text, cfg_coef=g.cfg_coef)

    def reset(self, seed: int) -> None:
        """Полный сброс потоковых состояний + повторная инициализация ГСЧ."""
        self.mimi.reset_streaming()
        self.lm_gen.reset_streaming()
        seed_all(seed)

    def run(self, pcm: np.ndarray, seed: int) -> dict[str, Any]:
        """Прогоняет подготовленный вход через модель. Возвращает сырые результаты."""
        torch = self.torch
        self.reset(seed)
        self._buf = []
        self._record = True
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        x = torch.from_numpy(pcm)[None, None].to(self.device)
        chunks = [c for c in x.split(FRAME, dim=2) if c.shape[-1] == FRAME]
        texts, pcms = [], []
        first = True
        t0 = time.time()
        n_steps = 0
        with torch.no_grad():
            for chunk in chunks:
                codes = self.mimi.encode(chunk)
                assert codes.shape[-1] == 1, codes.shape
                if first:
                    # как в moshi.run_inference: первый срез иначе заменяется initial-токенами
                    out = self.lm_gen.step(codes)
                    n_steps += 1
                    assert out is None
                    first = False
                out = self.lm_gen.step(codes)
                n_steps += 1
                if out is None:
                    continue
                texts.append(out[0, 0, 0])
                pcms.append(self.mimi.decode(out[:, 1:])[0, 0])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        wall = time.time() - t0
        self._record = False
        text_ids = torch.stack(texts).cpu().numpy().astype(np.int64)
        out_pcm = torch.cat(pcms).float().cpu().numpy()
        stats = torch.stack(self._buf).cpu().numpy()[: len(text_ids)]   # кадр j <-> вызов j
        self._buf = []
        peak_mb = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
        return dict(text_ids=text_ids, out_pcm=out_pcm, logit_stats=stats, wall_s=wall,
                    n_steps=n_steps, gpu_peak_mem_mb=peak_mb)

    def warmup(self) -> None:
        silent = np.zeros(FRAME * 8, dtype=np.float32)
        self.run(silent, seed=0)


# --------------------------------------------------------------------------------------
# Постобработка одного испытания
# --------------------------------------------------------------------------------------
def frame_window(j: int, start_s: float, end_s: float) -> str:
    t = j * FRAME_S
    if t <= start_s + 1e-9:
        return "pre"
    if t < end_s - 1e-9:
        return "during"
    return "post"


def _piece(tok, tid: int) -> str:
    return tok.id_to_piece(int(tid)).replace("\u2581", " ")


def build_record(runner: MoshiRunner, spec: TrialSpec, prep: Prepared, raw: dict[str, Any],
                 params: Params, out_dir: Path, exec_index: int) -> dict[str, Any]:
    tok = runner.tokenizer
    ids = raw["text_ids"]
    n_out = len(ids)
    ls = raw["logit_stats"]
    start_s, end_s = prep.speech_start_s, prep.speech_end_s

    events, by_win = [], {"pre": [], "during": [], "post": []}
    for j, tid in enumerate(ids):
        if int(tid) in (runner.pad_id, runner.epad_id):
            continue
        piece = _piece(tok, tid)
        w = frame_window(j, start_s, end_s)
        events.append(dict(frame=j, t_s=round(j * FRAME_S, 3), id=int(tid), piece=piece, window=w))
        by_win[w].append(piece)

    def join(pieces: list[str]) -> str:
        return "".join(pieces).strip()

    def words(pieces: list[str]) -> int:
        return sum(1 for s in pieces if s.startswith(" ")) + (1 if pieces and not pieces[0].startswith(" ") else 0)

    # аудио: уровень по кадрам
    frames = raw["out_pcm"][: n_out * FRAME].reshape(n_out, FRAME).astype(np.float64)
    dbfs = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-10)
    win = np.array([frame_window(j, start_s, end_s) for j in range(n_out)])          # окна для ТЕКСТА
    # Акустические кодбуки Moshi имеют задержку в 1 кадр: звук кадра j генерируется на шаге j+1,
    # т.е. после того, как модель услышала вход до (j+1)*80 мс. Поэтому окна для АУДИО сдвинуты.
    win_a = np.array([frame_window(j + 1, start_s, end_s) for j in range(n_out)])
    active = dbfs > params.audio_active_dbfs

    post_idx = np.where(win == "post")[0]
    post_ev = [e for e in events if e["window"] == "post"]
    speech_end_frame = int(math.ceil(end_s / FRAME_S - 1e-9))
    rw = int(round(params.response_window_s / FRAME_S))      # кадров в окне ответа
    pw = int(round(params.p_window_s / FRAME_S))
    resp_ev = [e for e in post_ev if e["frame"] < speech_end_frame + rw]
    resp_pieces = [e["piece"] for e in resp_ev]
    first_post = post_ev[0]["frame"] if post_ev else None
    last_ev = events[-1] if events else None
    p_speak = 1.0 - ls[:, 3]                     # 1 - P(pad) при реальном сэмплировании
    pwin = post_idx[post_idx < speech_end_frame + pw]    # первые p_window_s после стимула
    rwin = post_idx[post_idx < speech_end_frame + rw]
    pre_idx = np.where(win == "pre")[0]
    post_a = np.where(win_a == "post")[0]
    rwin_a = post_a[post_a < speech_end_frame + rw]
    pre_a = np.where(win_a == "pre")[0]

    metrics = dict(
        n_out_frames=int(n_out), speech_end_frame=speech_end_frame,
        n_tokens_pre=len(by_win["pre"]), n_tokens_during=len(by_win["during"]),
        n_tokens_post=len(by_win["post"]),
        n_words_pre=words(by_win["pre"]), n_words_during=words(by_win["during"]),
        n_words_post=words(by_win["post"]),
        # --- основное окно ответа (response_window_s после конца стимула) ---
        responded_win=bool(resp_ev), n_words_win=words(resp_pieces), text_win=join(resp_pieces),
        responded_post=bool(post_ev),
        first_post_latency_s=None if first_post is None else round((first_post - speech_end_frame) * FRAME_S, 3),
        last_token_t_s=None if last_ev is None else last_ev["t_s"],
        text_reaches_window_end=bool(last_ev and (n_out - last_ev["frame"]) * FRAME_S < 1.0),
        post_audio_active_s=round(float(active[post_a].sum() * FRAME_S), 3),
        win_audio_active_s=round(float(active[rwin_a].sum() * FRAME_S), 3),
        during_audio_active_s=round(float(active[win_a == "during"].sum() * FRAME_S), 3),
        pre_audio_active_s=round(float(active[pre_a].sum() * FRAME_S), 3),
        # --- непрерывные наблюдаемые (вероятности модели; зависят от seed через сэмплированную историю) ---
        p_speak_pw_mean=round(float(p_speak[pwin].mean()), 6) if len(pwin) else None,
        p_speak_raw_pw_mean=round(float((1.0 - ls[pwin, 0]).mean()), 6) if len(pwin) else None,   # по T=1 (годится и для greedy)
        p_speak_win_mean=round(float(p_speak[rwin].mean()), 6) if len(rwin) else None,
        p_speak_win_max=round(float(p_speak[rwin].max()), 6) if len(rwin) else None,
        p_speak_pre_mean=round(float(p_speak[pre_idx].mean()), 6) if len(pre_idx) else None,
        entropy_pw_mean=round(float(ls[pwin, 2].mean()), 5) if len(pwin) else None,
    )

    audio_rel = f"audio/{spec.trial_id}.wav"
    import sphn
    (out_dir / "audio").mkdir(parents=True, exist_ok=True)
    sphn.write_wav(str(out_dir / audio_rel), raw["out_pcm"].astype(np.float32), sample_rate=SR)

    def r(a, nd=5):
        return [round(float(v), nd) for v in a]

    return dict(
        schema_version=SCHEMA_VERSION, trial_id=spec.trial_id, exec_index=exec_index,
        status="ok", seed=spec.seed,
        stimulus=dataclasses.asdict(spec.stimulus),
        input=dict(lead_s=params.lead_s, tail_s=params.tail_s, trim=params.trim,
                   speech_start_s=round(start_s, 4), speech_end_s=round(end_s, 4),
                   total_s=round(prep.total_s, 4), n_input_frames=len(prep.pcm) // FRAME,
                   **prep.stats),
        sampling=runner.sampling_params(),
        output=dict(
            n_frames=int(n_out), text_events=events,
            text_full=join([e["piece"] for e in events]),
            text_pre=join(by_win["pre"]), text_during=join(by_win["during"]),
            text_post=join(by_win["post"]),
            audio_wav=audio_rel, audio_frame_dbfs=r(dbfs, 1),
            audio_sha256=hashlib.sha256(raw["out_pcm"].astype(np.float32).tobytes()).hexdigest(),
            # хеш выходного аудио, причинно предшествующего стимулу (кадры j с (j+1)*80 мс <= начало речи):
            # при одинаковом seed обязан совпадать у ВСЕХ испытаний (проверка отсутствия утечки состояния)
            audio_pre_sha256=hashlib.sha256(
                raw["out_pcm"][: len(pre_a) * FRAME].astype(np.float32).tobytes()).hexdigest(),
        ),
        logit_stats=dict(p_pad_raw=r(ls[:, 0]), p_epad_raw=r(ls[:, 1]), entropy_raw=r(ls[:, 2]),
                         p_pad_samp=r(ls[:, 3]), p_epad_samp=r(ls[:, 4])),
        metrics=metrics,
        timing=dict(wall_s=round(raw["wall_s"], 3),
                    ms_per_step=round(1000 * raw["wall_s"] / raw["n_steps"], 2),
                    gpu_peak_mem_mb=None if raw["gpu_peak_mem_mb"] is None else round(raw["gpu_peak_mem_mb"], 0)),
    )


def execute_trial(runner: MoshiRunner, spec: TrialSpec, params: Params, out_dir: Path,
                  exec_index: int) -> dict[str, Any]:
    prep = prepare_input(spec.stimulus, params)
    raw = runner.run(prep.pcm, spec.seed)
    return build_record(runner, spec, prep, raw, params, out_dir, exec_index)


# --------------------------------------------------------------------------------------
# Окружение / воспроизводимость
# --------------------------------------------------------------------------------------
def _git(*args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                              timeout=20).stdout.strip()
    except Exception:
        return None


def environment_info(runner: Optional[MoshiRunner]) -> dict[str, Any]:
    import torch
    info: dict[str, Any] = dict(
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        host=platform.node(), python=sys.version.split()[0], platform=platform.platform(),
        torch=torch.__version__, numpy=np.__version__,
        cuda_available=torch.cuda.is_available(), argv=sys.argv,
        git_commit=_git("rev-parse", "HEAD"),
        git_dirty_files=len((_git("status", "--porcelain", "--", str(HERE)) or "").splitlines()),
    )
    for pkg in ("moshi", "sphn"):
        try:
            info[pkg] = importlib_metadata.version(pkg)
        except Exception:
            info[pkg] = None
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda_runtime"] = torch.version.cuda
    if runner is not None:
        w = str(runner.ckpt.moshi_weights)
        m = re.search(r"snapshots/([0-9a-f]{40})", w)
        info["model"] = dict(hf_repo=runner.hf_repo, snapshot=m.group(1) if m else None,
                             moshi_weights=w, dtype=runner.dtype_name,
                             lm_gen_config=runner.ckpt.lm_gen_config,
                             sampling=runner.sampling_params(), model_load_s=round(runner.load_s, 1))
    return info


# --------------------------------------------------------------------------------------
# Планирование и оркестрация
# --------------------------------------------------------------------------------------
def stimulus_table(stimuli: list[Stimulus], params: Params) -> list[dict[str, Any]]:
    rows = []
    for s in stimuli:
        prep = prepare_input(s, params)
        rows.append({**dataclasses.asdict(s), **prep.stats})
    return rows


def build_plan(args: argparse.Namespace, params: Params) -> tuple[list[Stimulus], list[TrialSpec], list[dict]]:
    stimuli = select_stimuli(Path(params.ravdess_root), args.actors, args.statements, args.emotions,
                             args.intensity, args.repetitions)
    table = stimulus_table(stimuli, params)
    specs = [TrialSpec(f"{s.stim_id}_seed{seed}", s, seed) for s in stimuli for seed in args.seeds]
    if args.control_seeds > 0:
        ref = statistics.median(r["duration_s"] for r in table)
        sil = make_silence_stimulus(ref)
        specs += [TrialSpec(f"{sil.stim_id}_seed{seed}", sil, seed) for seed in range(args.control_seeds)]
    random.Random(args.order_seed).shuffle(specs)      # случайный порядок исполнения
    return stimuli, specs, table


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def flat_row(rec: dict[str, Any]) -> dict[str, Any]:
    s, i, o, m = rec["stimulus"], rec["input"], rec["output"], rec["metrics"]
    return dict(
        trial_id=rec["trial_id"], exec_index=rec["exec_index"], seed=rec["seed"], status=rec["status"],
        kind=s["kind"], actor=s["actor"], gender=s["gender"], statement=s["statement"],
        emotion=s["emotion"], intensity=s["intensity"], repetition=s["repetition"],
        intensity_fallback=s["intensity_fallback"], stim_duration_s=i.get("duration_s"),
        stim_rms_dbfs=i.get("rms_dbfs"), speech_start_s=i["speech_start_s"], speech_end_s=i["speech_end_s"],
        response_text=o["text_full"], text_pre=o["text_pre"], text_during=o["text_during"],
        text_post=o["text_post"], **m, audio_wav=o["audio_wav"],
        wall_s=rec["timing"]["wall_s"])


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def print_descriptive(records: list[dict[str, Any]]) -> None:
    """Только описательная сводка (БЕЗ статистических выводов) - для быстрой sanity-проверки."""
    ok = [r for r in records if r["status"] == "ok"]
    groups: dict[str, list[dict]] = {}
    for r in ok:
        groups.setdefault(r["stimulus"]["emotion"], []).append(r["metrics"])
    order = DEFAULT_EMOTIONS + [e for e in groups if e not in DEFAULT_EMOTIONS]
    hdr = (f"{'emotion':<10}{'n':>4}{'resp_win':>10}{'words_win':>11}{'lat_med_s':>11}"
           f"{'p_speak_pw':>12}{'words_pre':>11}")
    log.info("Описательная сводка (не статистический вывод):\n%s", hdr + "\n" + "\n".join(
        _desc_row(e, groups[e]) for e in order if e in groups))


def _desc_row(emo: str, ms: list[dict]) -> str:
    lat = [m["first_post_latency_s"] for m in ms if m["first_post_latency_s"] is not None]
    ps = [m["p_speak_pw_mean"] for m in ms if m["p_speak_pw_mean"] is not None]
    return (f"{emo:<10}{len(ms):>4}{statistics.mean(m['responded_win'] for m in ms):>10.2f}"
            f"{statistics.mean(m['n_words_win'] for m in ms):>11.2f}"
            f"{(statistics.median(lat) if lat else float('nan')):>11.2f}"
            f"{(statistics.mean(ps) if ps else float('nan')):>12.4f}"
            f"{statistics.mean(m['n_words_pre'] for m in ms):>11.2f}")


def design_check(records: list[dict[str, Any]]) -> bool:
    """Инвариант дизайна: до начала стимула вход одинаков (тишина), значит при одном seed
    выход модели в окне 'pre' обязан совпадать у ВСЕХ испытаний (в т.ч. контроля 'тишина').
    Любое расхождение = утечка состояния между испытаниями или недетерминизм."""
    by_seed: dict[int, set] = {}
    for r in records:
        if r["status"] == "ok":
            by_seed.setdefault(r["seed"], set()).add((r["output"]["text_pre"], r["output"]["audio_pre_sha256"]))
    bad = {s: len(v) for s, v in by_seed.items() if len(v) != 1}
    if bad:
        log.error("DESIGN CHECK FAILED: pre-окно различается внутри seed: %s", bad)
    else:
        log.info("DESIGN CHECK OK: pre-окно (текст + аудио) идентично у всех испытаний внутри каждого seed (%d seed)",
                 len(by_seed))
    return not bad


def run_worker_process(spec: TrialSpec, params: Params, args: argparse.Namespace, out_dir: Path,
                       exec_index: int) -> dict[str, Any]:
    """Режим `process`: каждое испытание в новом процессе (полная перезагрузка весов)."""
    job = dict(spec=dataclasses.asdict(spec), params=dataclasses.asdict(params), hf_repo=args.hf_repo,
               half=args.half, greedy=getattr(args, "greedy", False), device=args.device, out_dir=str(out_dir), exec_index=exec_index)
    tmp = out_dir / "_worker"
    tmp.mkdir(exist_ok=True)
    job_path, res_path = tmp / f"{spec.trial_id}.job.json", tmp / f"{spec.trial_id}.res.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "worker", "--job", str(job_path),
                           "--result", str(res_path)], capture_output=True, text=True)
    if proc.returncode != 0 or not res_path.exists():
        raise RuntimeError(f"worker failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")
    rec = json.loads(res_path.read_text(encoding="utf-8"))
    job_path.unlink(missing_ok=True)
    res_path.unlink(missing_ok=True)
    return rec


def error_record(spec: TrialSpec, exec_index: int, err: str) -> dict[str, Any]:
    return dict(schema_version=SCHEMA_VERSION, trial_id=spec.trial_id, exec_index=exec_index,
                status="error", seed=spec.seed, stimulus=dataclasses.asdict(spec.stimulus), error=err)


def cmd_run(args: argparse.Namespace) -> int:
    params = params_from_args(args)
    out_dir = Path(args.out_dir) if args.out_dir else HERE / "runs" / (
        dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_emotion_probe")
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    stimuli, specs, table = build_plan(args, params)
    write_csv(out_dir / "stimuli.csv", table)
    trials_path = out_dir / "trials.jsonl"
    done = {r["trial_id"] for r in read_jsonl(trials_path) if r["status"] == "ok"} if args.resume else set()
    todo = [(i, s) for i, s in enumerate(specs) if s.trial_id not in done]
    log.info("Дизайн: %d стимулов x %d seed + %d silence-контролей = %d испытаний; к выполнению: %d",
             len(stimuli), len(args.seeds), args.control_seeds, len(specs), len(todo))

    runner: Optional[MoshiRunner] = None
    if args.isolation == "reset":
        runner = MoshiRunner(args.hf_repo, args.device, args.half, args.greedy)
        runner.warmup()
    cfg = dict(args={k: v for k, v in vars(args).items() if k != "func"}, params=dataclasses.asdict(params),
               environment=environment_info(runner),
               plan=[dict(exec_index=i, trial_id=s.trial_id, seed=s.seed, stim_id=s.stimulus.stim_id)
                     for i, s in enumerate(specs)])
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=str), "utf-8")

    n_err, t_start = 0, time.time()
    with trials_path.open("a", encoding="utf-8") as fout:
        for k, (i, spec) in enumerate(todo, 1):
            try:
                if args.isolation == "reset":
                    rec = execute_trial(runner, spec, params, out_dir, i)
                else:
                    rec = run_worker_process(spec, params, args, out_dir, i)
            except Exception:
                n_err += 1
                rec = error_record(spec, i, traceback.format_exc())
                log.error("ОШИБКА в %s:\n%s", spec.trial_id, rec["error"])
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if rec["status"] == "ok":
                m = rec["metrics"]
                log.info("[%d/%d] %-34s seed=%d | words post=%d (pre=%d) lat=%s | %.1fs | %r", k, len(todo),
                         spec.stimulus.stim_id, spec.seed, m["n_words_post"], m["n_words_pre"],
                         m["first_post_latency_s"], rec["timing"]["wall_s"], rec["output"]["text_full"][:70])

    records = read_jsonl(trials_path)
    write_csv(out_dir / "trials.csv", [flat_row(r) for r in records if r["status"] == "ok"])
    print_descriptive(records)
    check_ok = design_check(records)
    log.info("Готово: %d испытаний, ошибок: %d, время %.1f мин. Результаты: %s",
             len(todo), n_err, (time.time() - t_start) / 60, out_dir)
    return 1 if (n_err or not check_ok) else 0


def cmd_plan(args: argparse.Namespace) -> int:
    params = params_from_args(args)
    setup_logging(None)
    stimuli, specs, table = build_plan(args, params)
    out = Path(args.out_dir) if args.out_dir else HERE / "runs" / "_plan"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "stimuli.csv", table)
    log.info("Стимулов: %d, испытаний (с seed и контролями): %d. Манифест: %s", len(stimuli), len(specs),
             out / "stimuli.csv")
    by: dict[str, list[dict]] = {}
    for r in table:
        by.setdefault(r["emotion"], []).append(r)
    log.info("%-9s %3s %9s %9s %9s", "emotion", "n", "dur_s", "rms_dbfs", "peak_dbfs")
    for e in DEFAULT_EMOTIONS:
        if e in by:
            rs = by[e]
            log.info("%-9s %3d %9.2f %9.2f %9.2f", e, len(rs), statistics.mean(x["duration_s"] for x in rs),
                     statistics.mean(x["rms_dbfs"] for x in rs), statistics.mean(x["peak_dbfs"] for x in rs))
    return 0


# --------------------------------------------------------------------------------------
# Selftest: независимость испытаний
# --------------------------------------------------------------------------------------
def _compare(a: dict, b: dict) -> dict[str, Any]:
    ta = [(e["frame"], e["id"]) for e in a["output"]["text_events"]]
    tb = [(e["frame"], e["id"]) for e in b["output"]["text_events"]]
    la, lb = a["logit_stats"], b["logit_stats"]
    d_logit = max(np.max(np.abs(np.array(la[k]) - np.array(lb[k]))) for k in la)
    return dict(text_identical=ta == tb, audio_identical=a["output"]["audio_sha256"] == b["output"]["audio_sha256"],
                max_abs_diff_logit_stats=float(d_logit), n_text_events=(len(ta), len(tb)))


def cmd_selftest(args: argparse.Namespace) -> int:
    params = params_from_args(args)
    setup_logging(None)
    out_dir = Path(args.out_dir) if args.out_dir else HERE / "runs" / "_selftest"
    out_dir.mkdir(parents=True, exist_ok=True)
    stims = select_stimuli(Path(params.ravdess_root), [1, 2], [1], ["happy", "angry"], "normal", [1])
    sA, sB = stims[0], stims[-1]
    seed = 0
    A = TrialSpec("selftest_A", sA, seed)
    B = TrialSpec("selftest_B", sB, seed)
    runner = MoshiRunner(args.hf_repo, args.device, args.half, args.greedy)
    runner.warmup()
    res = {}
    for i, (name, spec) in enumerate([("A1", A), ("B1", B), ("A2", A), ("B2", B)]):
        res[name] = execute_trial(runner, TrialSpec(f"selftest_{name}", spec.stimulus, spec.seed), params, out_dir, i)
        log.info("%s: %r", name, res[name]["output"]["text_full"][:80])
    # seed sanity: другой seed на том же входе
    res["A_seed1"] = execute_trial(runner, TrialSpec("selftest_Aseed1", sA, 1), params, out_dir, 9)
    # освобождаем GPU: на 24 ГБ две копии 7B-модели не помещаются (runner <-> lm_gen образуют цикл ссылок)
    import gc
    import torch
    del runner
    gc.collect()
    torch.cuda.empty_cache()
    log.info("GPU после освобождения: allocated=%.2f ГБ", torch.cuda.memory_allocated() / 2 ** 30)
    # свежий процесс
    fresh = run_worker_process(TrialSpec("selftest_A_fresh", sA, seed), params, args, out_dir, 10)

    c1 = _compare(res["A1"], res["A2"])
    c2 = _compare(res["B1"], res["B2"])
    c3 = _compare(res["A1"], fresh)
    c4 = _compare(res["A1"], res["B1"])
    c5 = _compare(res["A1"], res["A_seed1"])
    log.info("A1 vs A2 (после испытания B, тот же seed)   : %s", c1)
    log.info("B1 vs B2                                    : %s", c2)
    log.info("A1 (reset в процессе) vs A (свежий процесс) : %s", c3)
    log.info("A1 vs B1 (другой стимул, тот же seed)       : %s  <- ожидаемо ОТЛИЧАЕТСЯ", c4)
    log.info("A1 vs A seed=1 (другой seed)                : %s  <- ожидаемо ОТЛИЧАЕТСЯ", c5)
    ok = all(c["text_identical"] and c["audio_identical"] and c["max_abs_diff_logit_stats"] == 0.0
             for c in (c1, c2, c3)) and not c4["audio_identical"] and not c5["audio_identical"]
    exact = all(c["audio_identical"] for c in (c1, c2, c3))
    log.info("SELFTEST: %s (побитовое совпадение reset/повтор/свежий процесс: %s)",
             "PASS" if ok else "FAIL", exact)
    (out_dir / "selftest.json").write_text(json.dumps(dict(
        A1_vs_A2=c1, B1_vs_B2=c2, A1_vs_fresh=c3, A1_vs_B1=c4, A1_vs_Aseed1=c5, passed=ok), indent=2), "utf-8")
    return 0 if ok else 2


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Калибровка на УСЛОВИИ 'тишина' (эмоциональные данные не используются):
    1) когда заканчивается спонтанное приветствие Moshi -> минимальный `--lead-s`;
    2) как часто Moshi говорит сам после приветствия (базовый уровень для контроля);
    3) средний уровень собственной речи Moshi -> ориентир для `--rms-normalize-dbfs`."""
    params = params_from_args(args)
    setup_logging(None)
    out_dir = Path(args.out_dir) if args.out_dir else HERE / "runs" / "_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = MoshiRunner(args.hf_repo, args.device, args.half, args.greedy)
    runner.warmup()
    n_frames = int(round(args.calib_s / FRAME_S))
    pcm = np.zeros(n_frames * FRAME, dtype=np.float32)
    rows = []
    for seed in range(args.calib_seeds):
        raw = runner.run(pcm, seed)
        ids = raw["text_ids"]
        ev = [(round(j * FRAME_S, 2), _piece(runner.tokenizer, t)) for j, t in enumerate(ids)
              if int(t) not in (runner.pad_id, runner.epad_id)]
        times = [t for t, _ in ev]
        o_start = times[0] if times else None
        o_end = None
        if times:                      # "приветствие" = первая серия токенов с паузами < 2 с
            o_end = times[0]
            for t in times[1:]:
                if t - o_end > 2.0:
                    break
                o_end = t
        later = [(t, p) for t, p in ev if o_end is not None and t > o_end]
        frames = raw["out_pcm"][: len(ids) * FRAME].reshape(len(ids), FRAME).astype(np.float64)
        db = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-10)
        act = db > params.audio_active_dbfs
        level = float(10 * np.log10(np.mean(frames[act] ** 2) + 1e-12)) if act.any() else None
        rows.append(dict(seed=seed, opening_start_s=o_start, opening_end_s=o_end,
                         opening_text="".join(p for t, p in ev if o_end is not None and t <= o_end).strip(),
                         n_later_events=len(later), later_events=later, active_speech_level_dbfs=level))
        log.info("seed %2d: приветствие %s..%s с %r | позже: %d токенов %s | уровень речи %s дБFS", seed, o_start,
                 o_end, rows[-1]["opening_text"][:45], len(later), [t for t, _ in later][:6],
                 None if level is None else round(level, 1))
    ends = [r["opening_end_s"] for r in rows if r["opening_end_s"] is not None]
    levels = [r["active_speech_level_dbfs"] for r in rows if r["active_speech_level_dbfs"] is not None]
    rec_lead = math.ceil((max(ends) + args.lead_margin_s) * 2) / 2 if ends else None
    summary = dict(calib_s=args.calib_s, n_seeds=args.calib_seeds,
                   opening_end_max_s=max(ends) if ends else None,
                   opening_end_median_s=statistics.median(ends) if ends else None,
                   seeds_with_later_speech=sum(1 for r in rows if r["n_later_events"] > 0),
                   recommended_lead_s=rec_lead, lead_margin_s=args.lead_margin_s,
                   moshi_active_speech_level_dbfs_median=statistics.median(levels) if levels else None)
    log.info("КАЛИБРОВКА: %s", summary)
    (out_dir / "calibration.json").write_text(json.dumps(dict(summary=summary, per_seed=rows), indent=2,
                                                           ensure_ascii=False), "utf-8")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    """Пост-фактум проверка: n случайных испытаний прогона перезапускаются в СВЕЖЕМ процессе
    (полная перезагрузка весов) и сравниваются с записанными результатами."""
    run_dir = Path(args.run_dir)
    setup_logging(None)
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    params = Params(**cfg["params"])
    recs = [r for r in read_jsonl(run_dir / "trials.jsonl") if r["status"] == "ok"]
    picked = random.Random(args.verify_seed).sample(recs, min(args.n, len(recs)))
    ns = argparse.Namespace(hf_repo=cfg["args"]["hf_repo"], half=cfg["args"]["half"],
                            greedy=cfg["args"].get("greedy", False), device=cfg["args"]["device"])
    tmp_dir = run_dir / "_verify"
    tmp_dir.mkdir(exist_ok=True)
    all_ok = True
    for rec in picked:
        spec = TrialSpec(rec["trial_id"] + "_verify", Stimulus(**rec["stimulus"]), rec["seed"])
        fresh = run_worker_process(spec, params, ns, tmp_dir, rec["exec_index"])
        c = _compare(rec, fresh)
        ok = c["text_identical"] and c["audio_identical"] and c["max_abs_diff_logit_stats"] == 0.0
        all_ok &= ok
        log.info("%-40s %s %s", rec["trial_id"], "IDENTICAL" if ok else "DIFFERS", c)
    log.info("VERIFY: %s (%d испытаний перезапущено в свежем процессе)", "PASS" if all_ok else "FAIL", len(picked))
    (run_dir / f"verify_seed{args.verify_seed}.json").write_text(json.dumps(dict(n=len(picked), passed=all_ok,
                                                          trials=[r["trial_id"] for r in picked]), indent=2), "utf-8")
    return 0 if all_ok else 2


def cmd_worker(args: argparse.Namespace) -> int:
    setup_logging(None, quiet=True)
    job = json.loads(Path(args.job).read_text(encoding="utf-8"))
    sd = job["spec"]
    spec = TrialSpec(sd["trial_id"], Stimulus(**sd["stimulus"]), sd["seed"])
    params = Params(**job["params"])
    runner = MoshiRunner(job["hf_repo"], job["device"], job["half"], job.get("greedy", False))
    rec = execute_trial(runner, spec, params, Path(job["out_dir"]), job["exec_index"])
    rec["timing"]["model_load_s"] = round(runner.load_s, 1)
    Path(args.result).write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def setup_logging(logfile: Optional[Path], quiet: bool = False) -> None:
    log.handlers.clear()
    log.setLevel(logging.WARNING if quiet else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    if logfile is not None:
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)


def params_from_args(a: argparse.Namespace) -> Params:
    return Params(lead_s=a.lead_s, tail_s=a.tail_s, trim=not a.no_trim, trim_rel_db=a.trim_rel_db,
                  rms_normalize_dbfs=a.rms_normalize_dbfs, audio_active_dbfs=a.audio_active_dbfs,
                  response_window_s=a.response_window_s, p_window_s=a.p_window_s,
                  ravdess_root=str(Path(a.ravdess_root).resolve()))


def add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ravdess-root", default=str(DEFAULT_RAVDESS))
    p.add_argument("--actors", type=int, nargs="+", default=[1, 2, 3, 4],
                   help="по умолчанию 01-04: 2 мужских (нечётные) + 2 женских (чётные)")
    p.add_argument("--statements", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    p.add_argument("--emotions", nargs="+", default=DEFAULT_EMOTIONS, choices=list(EMOTION_CODES))
    p.add_argument("--intensity", choices=["normal", "strong"], default="normal",
                   help="normal доступна для всех 6 эмоций (сбалансированный дизайн)")
    p.add_argument("--repetitions", type=int, nargs="+", default=[1], choices=[1, 2],
                   help="какие дубли записи брать (2 -> контроль 'дубль-к-дублю')")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2],
                   help="seed = номер реплики; один и тот же для всех условий (common random numbers)")
    p.add_argument("--control-seeds", type=int, default=20,
                   help="число seed для контроля 'тишина' (0 - без контроля)")
    p.add_argument("--order-seed", type=int, default=20261126, help="seed случайного порядка испытаний")
    p.add_argument("--lead-s", type=float, default=Params.lead_s,
                   help="тишина ДО стимула; должна превышать длительность спонтанного приветствия (calibrate)")
    p.add_argument("--tail-s", type=float, default=Params.tail_s, help="тишина ПОСЛЕ стимула (окно наблюдения)")
    p.add_argument("--response-window-s", type=float, default=Params.response_window_s,
                   help="основное окно ответа после конца стимула (для метрик *_win)")
    p.add_argument("--p-window-s", type=float, default=Params.p_window_s,
                   help="окно усреднения детерминированной P(speak) после конца стимула")
    p.add_argument("--no-trim", action="store_true", help="не обрезать тишину по краям клипа")
    p.add_argument("--trim-rel-db", type=float, default=40.0)
    p.add_argument("--rms-normalize-dbfs", type=float, default=None,
                   help="нормировать RMS стимула (по умолчанию нет: громкость - часть эмоции)")
    p.add_argument("--audio-active-dbfs", type=float, default=-50.0)
    p.add_argument("--hf-repo", default="kyutai/moshika-pytorch-bf16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--half", action="store_true", help="fp16 вместо bf16")
    p.add_argument("--greedy", action="store_true",
                   help="жадное декодирование (без сэмплирования): один детерминированный ответ на клип; "
                        "используйте --seeds 0 --control-seeds 1")
    p.add_argument("--out-dir", default=None)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan", help="сетка стимулов без GPU")
    add_common(p_plan)
    p_plan.set_defaults(func=cmd_plan)
    p_self = sub.add_parser("selftest", help="проверка независимости испытаний")
    add_common(p_self)
    p_self.set_defaults(func=cmd_selftest, isolation="process")
    p_run = sub.add_parser("run", help="провести эксперимент")
    add_common(p_run)
    p_run.add_argument("--isolation", choices=["reset", "process"], default="reset",
                       help="reset: сброс состояний в процессе; process: новый процесс на каждое испытание")
    p_run.add_argument("--resume", action="store_true", help="пропустить уже выполненные испытания в --out-dir")
    p_run.set_defaults(func=cmd_run)
    p_cal = sub.add_parser("calibrate", help="калибровка lead/уровня на условии 'тишина'")
    add_common(p_cal)
    p_cal.add_argument("--calib-s", type=float, default=20.0)
    p_cal.add_argument("--calib-seeds", type=int, default=20)
    p_cal.add_argument("--lead-margin-s", type=float, default=2.0,
                       help="запас после самого позднего окончания приветствия")
    p_cal.set_defaults(func=cmd_calibrate)
    p_ver = sub.add_parser("verify", help="перезапуск n случайных испытаний прогона в свежих процессах")
    p_ver.add_argument("--run-dir", required=True)
    p_ver.add_argument("--n", type=int, default=6)
    p_ver.add_argument("--verify-seed", type=int, default=7)
    p_ver.set_defaults(func=cmd_verify)
    p_w = sub.add_parser("worker")
    p_w.add_argument("--job", required=True)
    p_w.add_argument("--result", required=True)
    p_w.set_defaults(func=cmd_worker)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
