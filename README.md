# Edge Perception: Quantisation, Reliability and Confidence Calibration

MSc Data Science and Analytics, University of Hertfordshire.
Author: Faizan Shafi Seroo. Supervisor: Dr Grigorios Skaltsas.

## Project

An Empirical Evaluation of Quantisation Effects on Reliability and
Confidence Calibration of Real-Time Edge-Based Object Detection Systems.

This repository contains the code and results for Phase 1 of the project. It
evaluates how FP32, FP16 and INT8 quantisation of YOLOv8n, run with Intel
OpenVINO on a CPU, affects detector confidence and calibration under input
degradation.

## Notebooks

| Notebook | Purpose |
|---|---|
| `evaluation_day03.ipynb` | FP32 baseline video inference |
| `FP32_COCO_Benchmark.ipynb` | FP32 COCO benchmark |
| `FP16_model.ipynb` | FP16 export and evaluation |
| `degredation_pipeline.ipynb` | Degraded-input dataset construction |
| `Degredation_experiments.ipynb` | 24-condition experiments |
| `Confidence_analysis.ipynb` | Confidence distribution analysis |
| `ece_calibration.ipynb` | ECE and reliability diagrams |
| `statistical_analysis.ipynb` | Non-parametric significance tests |

## Environment

Intel Core i5 laptop CPU, Windows 11, no GPU. Python packages are listed in
`requirements.txt`.

## Manuscript

Phase 1 manuscript: [PDF](seroo_skaltsas_phase1_confidence_calibration_2026.pdf)

## Phase 2

The follow-up conformal-coverage study is in a separate repository:
[conformal-coverage-quantised-yolov8n](https://github.com/FaizanShafi454/conformal-coverage-quantised-yolov8n).
