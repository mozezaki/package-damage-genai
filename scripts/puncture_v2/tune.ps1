param([string]$Python="python")
$ErrorActionPreference="Stop"
foreach ($seed in 42,43,44) {
    $out="cohort_v1/siglip_tune_$seed"
    if (Test-Path "$out/results.json") {continue}
    & $Python -u ../../scripts/puncture_v2/classify.py cohort_v1/manifest.csv $out --model siglip --local-model weights/siglip --arm mixed --per-class 300 --epochs 5 --tune --seed $seed *> "$out.log"
    if ($LASTEXITCODE -ne 0) {throw "Check $out.log"}
}
