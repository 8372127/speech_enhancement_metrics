"""Calculate objective speech enhancement metrics from audio files."""

# 在 evaluate.py 所在目录运行，先执行 conda activate tools。
#
# 数据目录示例
# data/
# ├── clean/
# │   ├── spk1/001.wav
# │   └── spk2/002.wav
# ├── enhanced/
# │   ├── spk1/001.wav
# │   └── spk2/002.wav
# ├── clean.scp
# └── enhanced.scp
#
# 单对音频，参考和增强音频应事先对齐
# python evaluate.py -r data/clean/spk1/001.wav -e data/enhanced/spk1/001.wav
#
# 批量目录，递归扫描增强目录，按相同的相对路径配对
# python evaluate.py -r data/clean -e data/enhanced --jobs 4 -o scores.csv
#
# SCP 清单每行写一个语音 ID 和一个音频路径，两个清单按 ID 配对。
# 相对路径优先从清单所在目录解析。
# data/clean.scp 内容
# utt001 clean/spk1/001.wav
# utt002 clean/spk2/002.wav
# data/enhanced.scp 内容
# utt001 enhanced/spk1/001.wav
# utt002 enhanced/spk2/002.wav
# python evaluate.py -r data/clean.scp -e data/enhanced.scp --metrics stoi estoi -o scores.csv
#
# 只计算 DNSMOS 时只需提供增强音频
# python evaluate.py -e data/enhanced --metrics dnsmos -o dnsmos.csv
#
# 省略 --metrics 会计算全部指标，省略 -o 会将 CSV 写到标准输出。
# 有 CUDA 环境时可加 --device cuda，PESQ 仍在 CPU 上运行。

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf

from metrics.dnsmos import DNSMOS, DNSMOS_COLUMNS
from metrics.pesq_metrics import PESQ_RATES, pesq_score, pesq_scores
from metrics.si_sdr import si_sdr


METRICS = ("si-sdr", "pesq-wb", "pesq-nb", "stoi", "estoi", "dnsmos")
STOI_METRICS = {"stoi", "estoi"}
ARRAY_METRICS = {"si-sdr", *STOI_METRICS}
CUDA_METRICS = ARRAY_METRICS | {"dnsmos"}
PESQ_MODES = {"pesq": "wb", "pesq-wb": "wb", "pesq-nb": "nb"}
SCORE_ERRORS = (ValueError, RuntimeError, RuntimeWarning, MemoryError)
AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff", ".au"}


def read_scp(manifest):
    files = {}
    with manifest.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            entry = line.strip()
            if not entry or entry.startswith("#"):
                continue
            fields = entry.split(maxsplit=1)
            if len(fields) != 2:
                raise ValueError(f"{manifest}:{line_number}: expected an utterance ID and audio path")
            utterance, location = fields
            if utterance in files:
                raise ValueError(f"{manifest}:{line_number}: duplicate utterance ID {utterance}")
            if location.endswith("|"):
                raise ValueError(f"{manifest}:{line_number}: SCP entries must specify audio file paths")
            path = Path(location).expanduser()
            if not path.is_absolute():
                relative_to_manifest = manifest.parent / path
                if relative_to_manifest.is_file() or not path.is_file():
                    path = relative_to_manifest
            files[utterance] = path
    if not files:
        raise ValueError(f"No audio entries found in {manifest}")
    return files


def audio_pairs(enhanced, reference):
    enhanced_is_scp, reference_is_scp = (
        path is not None and path.suffix.lower() == ".scp" and not path.is_dir()
        for path in (enhanced, reference)
    )
    if enhanced_is_scp or reference_is_scp:
        if not enhanced_is_scp or (reference is not None and not reference_is_scp):
            raise ValueError("SCP evaluation requires a .scp manifest for each input")
        enhanced_files = read_scp(enhanced)
        reference_files = read_scp(reference) if reference is not None else {}
        return [(utterance, path, reference_files.get(utterance)) for utterance, path in enhanced_files.items()]

    if enhanced.is_file():
        if reference is not None and not reference.is_file():
            raise ValueError(f"Expected a reference file: {reference}")
        return [(enhanced.name, enhanced, reference)]
    if not enhanced.is_dir():
        raise ValueError(f"Enhanced audio path does not exist: {enhanced}")
    if reference is not None and not reference.is_dir():
        raise ValueError(f"Expected a reference directory: {reference}")

    pairs = []
    for path in sorted(enhanced.rglob("*")):
        if path.suffix.lower() in AUDIO_SUFFIXES and path.is_file():
            relative = path.relative_to(enhanced)
            pairs.append((relative.as_posix(), path, reference / relative if reference else None))
    if not pairs:
        raise ValueError(f"No supported audio files found in {enhanced}")
    return pairs


def read_audio(path):
    if not path.is_file():
        raise ValueError(f"Audio file does not exist: {path}")
    channels, rate = sf.read(path, dtype="float64", always_2d=True)
    if len(channels) == 0 or not np.isfinite(channels).all():
        raise ValueError(f"Audio is empty or contains non-finite samples: {path}")
    if channels.shape[1] == 1:
        return channels[:, 0], rate
    return channels.mean(axis=1), rate


def resample(audio, rate, target_rate):
    if rate == target_rate:
        return audio
    from scipy.signal import resample_poly

    return resample_poly(audio, target_rate, rate)


def check_duration(clean, clean_rate, enhanced, enhanced_rate):
    length_difference = abs(len(clean) * enhanced_rate - len(enhanced) * clean_rate)
    # Different sample grids can represent the same duration to within one sample.
    tolerance = max(clean_rate, enhanced_rate) if clean_rate != enhanced_rate else 0
    if length_difference > tolerance:
        raise ValueError(
            f"Audio lengths differ ({len(clean)} samples at {clean_rate} Hz and "
            f"{len(enhanced)} samples at {enhanced_rate} Hz). Align the files before scoring."
        )


def aligned_pair(clean, clean_rate, enhanced, enhanced_rate, target_rate):
    clean = resample(clean, clean_rate, target_rate)
    enhanced = resample(enhanced, enhanced_rate, target_rate)
    length = min(len(clean), len(enhanced))
    return clean[:length], enhanced[:length]


def evaluate_pair(enhanced_path, reference_path, metrics, dnsmos, array_module=np, pesq_jobs=1):
    enhanced, enhanced_rate = read_audio(enhanced_path)
    scores = {}
    errors = []
    if dnsmos is not None:
        try:
            scores.update(dnsmos(enhanced, enhanced_rate))
        except (ValueError, RuntimeError, MemoryError) as error:
            errors.append(f"dnsmos: {error}")
    if reference_path is None:
        if any(metric != "dnsmos" for metric in metrics):
            errors.append("Utterance ID is missing from the reference SCP manifest")
        return scores, errors

    try:
        clean, clean_rate = read_audio(reference_path)
        check_duration(clean, clean_rate, enhanced, enhanced_rate)
    except (ValueError, RuntimeError) as error:
        errors.append(str(error))
        return scores, errors

    stoi_metrics = [metric for metric in metrics if metric in STOI_METRICS]
    aligned = None
    if not ARRAY_METRICS.isdisjoint(metrics):
        aligned = aligned_pair(clean, clean_rate, enhanced, enhanced_rate, clean_rate)
    if stoi_metrics:
        try:
            from metrics.stoi_metrics import stoi_scores

            scores.update(stoi_scores(*aligned, clean_rate, stoi_metrics, array_module))
        except SCORE_ERRORS as error:
            errors.extend(f"{metric}: {error}" for metric in stoi_metrics)

    pesq_recordings = {}
    for metric in metrics:
        try:
            if metric == "si-sdr":
                scores[metric] = si_sdr(*aligned, array_module=array_module)
            elif metric in PESQ_MODES:
                mode = PESQ_MODES[metric]
                rate = PESQ_RATES[mode]
                if aligned is not None and rate == clean_rate:
                    pesq_pair = aligned
                else:
                    pesq_pair = aligned_pair(clean, clean_rate, enhanced, enhanced_rate, rate)
                if pesq_jobs > 1:
                    pesq_recordings[metric] = (*pesq_pair, rate, mode)
                else:
                    scores[metric] = pesq_score(*pesq_pair, rate, mode)
        except SCORE_ERRORS as error:
            errors.append(f"{metric}: {error}")
    if pesq_recordings:
        pesq_results, pesq_errors = pesq_scores(pesq_recordings, pesq_jobs)
        scores.update(pesq_results)
        errors.extend(pesq_errors)
    return scores, errors


@lru_cache(maxsize=1)
def load_dnsmos(p835_threads, device):
    return DNSMOS(p835_threads=p835_threads, device=device)


@lru_cache(maxsize=1)
def load_cuda_arrays():
    try:
        import cupy
    except ImportError as error:
        raise RuntimeError("CUDA SI-SDR, STOI and ESTOI require cupy-cuda12x") from error
    try:
        has_device = cupy.cuda.runtime.getDeviceCount() > 0
    except cupy.cuda.runtime.CUDARuntimeError as error:
        raise RuntimeError(f"Could not start CuPy CUDA: {error}") from error
    if not has_device:
        raise RuntimeError("CuPy found no CUDA device")
    return cupy


def score_pair(pair, metrics, p835_threads, device, pesq_jobs=1):
    name, enhanced, reference = pair
    if metrics == ("dnsmos",):
        reference = None
    dnsmos = load_dnsmos(p835_threads, device) if "dnsmos" in metrics else None
    use_cuda_arrays = device == "cuda" and not ARRAY_METRICS.isdisjoint(metrics)
    array_module = load_cuda_arrays() if use_cuda_arrays else np
    try:
        scores, errors = evaluate_pair(enhanced, reference, metrics, dnsmos, array_module, pesq_jobs)
    except (ValueError, RuntimeError) as error:
        scores, errors = {}, [str(error)]
    return name, scores, errors


def merge_results(cuda_results, cpu_results):
    # Both iterators follow input order. Advancing the CUDA iterator first lets
    # the CPU pool work while the main process scores the current pair.
    for (name, cuda_scores, cuda_errors), (_, cpu_scores, cpu_errors) in zip(cuda_results, cpu_results, strict=True):
        errors = list(dict.fromkeys([*cuda_errors, *cpu_errors]))
        yield name, {**cuda_scores, **cpu_scores}, errors


def available_cpus():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def write_scores(output, results, metrics):
    columns = []
    for metric in metrics:
        columns.extend(DNSMOS_COLUMNS if metric == "dnsmos" else (metric,))
    writer = csv.DictWriter(output, fieldnames=["file", *columns], lineterminator="\n")
    writer.writeheader()
    values = {column: [] for column in columns}
    failed = False
    evaluated = 0
    for evaluated, (name, scores, errors) in enumerate(results, start=1):
        row = {"file": name}
        for column, score in scores.items():
            if np.isnan(score):
                errors.append(f"{column}: score is undefined")
                continue
            row[column] = f"{score:.6f}"
            values[column].append(score)
        for error in errors:
            print(f"{name}: {error}", file=sys.stderr)
        failed |= bool(errors)
        writer.writerow(row)

    print(f"Files evaluated: {evaluated}", file=sys.stderr)
    with np.errstate(invalid="ignore"):
        for column, scores in values.items():
            mean = f"{np.mean(scores):.6f}" if scores else "unavailable"
            print(f"{column}: {mean} (n={len(scores)})", file=sys.stderr)
    return int(failed)


def run_batch(args, pairs, metrics):
    jobs = min(args.jobs, len(pairs))
    cpu_count = available_cpus()
    p835_threads = min(args.dnsmos_threads, max(1, cpu_count // jobs))

    cuda_selection = CUDA_METRICS if args.device == "cuda" else set()
    cuda_metrics = tuple(metric for metric in metrics if metric in cuda_selection)
    cpu_metrics = tuple(metric for metric in metrics if metric not in cuda_selection)

    if not ARRAY_METRICS.isdisjoint(cuda_metrics):
        load_cuda_arrays()
    if "dnsmos" in cuda_metrics or (jobs == 1 and "dnsmos" in metrics):
        load_dnsmos(p835_threads, args.device)

    score = partial(
        score_pair,
        metrics=metrics,
        p835_threads=p835_threads,
        device=args.device,
        pesq_jobs=min(args.jobs, cpu_count) if len(pairs) == 1 else 1,
    )
    with ExitStack() as stack:
        stream = sys.stdout
        if args.output is not None:
            stream = stack.enter_context(args.output.open("w", encoding="utf-8", newline=""))
        results = map(score, pairs)
        if jobs > 1 and cpu_metrics:
            if ARRAY_METRICS.issuperset(cpu_metrics):
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=jobs))
            else:
                pool = stack.enter_context(ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")))
            cpu_score = partial(score, metrics=cpu_metrics, device="cpu")
            results = pool.map(cpu_score, pairs)
            if cuda_metrics:
                cuda_score = partial(score, metrics=cuda_metrics)
                results = merge_results(map(cuda_score, pairs), results)
        return write_scores(stream, results, metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-e", "--enhanced", type=Path, required=True, help="audio file, directory, or .scp manifest",
    )
    parser.add_argument(
        "-r", "--reference", type=Path, help="matching clean file, directory, or .scp manifest",
    )
    parser.add_argument(
        "--metrics", nargs="+", type=str.lower, choices=(*METRICS, "pesq"),
        help="metrics to compute (defaults to all, with separate PESQ WB and NB scores)",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda", help="device for SI-SDR, STOI, ESTOI and DNSMOS",
    )
    parser.add_argument(
        "--dnsmos-threads", type=int, default=4,
        help="maximum CPU threads per DNSMOS P.835 session (default: 4)",
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="CPU workers for files or long PESQ recordings (default: 4)",
    )
    parser.add_argument("-o", "--output", type=Path, help="write per-file scores to a CSV (default: stdout)")
    args = parser.parse_args()
    for option, value in (("--jobs", args.jobs), ("--dnsmos-threads", args.dnsmos_threads)):
        if value < 1:
            parser.error(f"{option} must be at least 1")
    metrics = tuple(dict.fromkeys(args.metrics or METRICS))
    reference = None if metrics == ("dnsmos",) else args.reference
    if reference is None and metrics != ("dnsmos",):
        parser.error("--reference is required for SI-SDR, PESQ, STOI and ESTOI")
    if args.output is not None and args.output.suffix.lower() != ".csv":
        parser.error("--output must have a .csv extension")

    try:
        pairs = audio_pairs(args.enhanced, reference)
        if args.output is not None:
            output_path = args.output.resolve()
            input_paths = [args.enhanced, reference]
            input_paths.extend(path for _, enhanced, clean in pairs for path in (enhanced, clean))
            if any(path is not None and path.resolve() == output_path for path in input_paths):
                parser.error("--output must be different from the input files")
        return run_batch(args, pairs, metrics)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
