# Anime Art Coach v15 · 開發預覽 / Development preview

這是階段 1–4 的原型，不是正式發行版。R2 仍是讀圖基準；R3/R4/R5 僅供實驗或人工覆核，不會自動修改原圖。真實作品的肩帶仍可能被漏判，第 4 階段盲驗未通過，未進入第 5 階段。此分支不包含模型權重、真實畫稿、盲驗資料或研究用執行腳本。

This is a stage 1–4 prototype, not a release. R2 remains the baseline; R3/R4/R5 are review-only experiments and do not write back to source images. Real shoulder straps remain a known failure case. Stage 4 is not accepted, and stage 5 has not begun. No model weights, original artwork, blind-review data, or internal evaluation runners are distributed here.

## 本機執行 / Local usage

Install the repository's dependencies with `python -m pip install -r requirements-studio.txt` in a dedicated local environment. Use only artwork you have permission to process. Store work and results outside tracked files.

- `python preview-v15/local/coach.py --help`: preview candidates, repair only a confirmed bounded mask, and roll back. This prototype only handles an isolated white stroke on red hair. It is not a general retouching tool. Inspect `locate --help`, `repair --help` and `rollback --help` for exact arguments.
- `python preview-v15/local/circle_from_screenshots.py --help`: build a native-image selection from clean and annotated screenshots of the same view.
- R2 requires an unchanged v14 checkout at `8f37eaf477aac37db19453941cc96a2667d9a1f5`, and its verified local ONNX files under `models/studio/`. From this branch, create a separate checkout with `git worktree add --detach ../aac-v14-runtime 8f37eaf477aac37db19453941cc96a2667d9a1f5`. Then inspect `python preview-v15/anime-art-coach-v15-read/read.py --help`. Set `--repo ../aac-v14-runtime` and choose a new output directory directly inside `preview-v15/anime-art-coach-v15-read/`. No model is downloaded automatically by this preview.
- R4 and R5 expose algorithm modules only. Their internal runners depend on held-out evaluation assets and are not part of the public preview.
