# VLM_Enc_VQA_ViLT

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | public pretrained weights, inference only |
| Data | KITTI-MOTS test frames, balanced yes/no questions |
| Verdict | **fail** - answers near chance |
| Metric | yes/no accuracy = **0.4** (reference: chance / trivial baseline = 0.5) |
| Compute | 0.003 GPU-h on one RTX 4090, seed 777 |


## Status: FAILED the first-pass (S) check

This repository is published on purpose as a **negative result**, so that the attempt, the code and the numbers are
visible. Under the fixed S budget (no tuning) the model did not pass:

- Reason: answers near chance.
- yes/no accuracy = **0.4**, reference (chance / trivial baseline) = 0.5.
- Inference only (public weights): no training loss.

This is **not** a claim that the method does not work. Likely causes are the short budget, the very small benchmark,
or a simplification in our implementation (see the docstring of the script in `code/`).

## Feedback wanted

**If you have made this model work, please tell us.** Open an Issue or a Pull Request with what you did:
settings (steps, learning rate, batch size, augmentation, prompt), library versions, the metric you reached, and a
link to your code or log. Fixes to our implementation are very welcome.

이 모델을 성공적으로 학습·실행하신 분은 Issue나 Pull Request로 설정, 버전, 결과를 알려 주세요. 구현 수정 제안도 환영합니다.

## Notes

dandelin/vilt-b32-finetuned-vqa; 100 balanced questions; said yes 86

## Method and Workshop deviations

See the docstring at the top of `code/vlm.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/vlm.py --model vilt
python - <<'EOF'
import json; print(json.load(open("runs/vlm_vilt/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
