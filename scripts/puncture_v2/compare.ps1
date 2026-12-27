param([string]$Model,[string]$Python="python")
$ErrorActionPreference="Stop"
if (!(Test-Path "weights/$Model/revision.txt")) {throw "Fetch checkpoint first"}
foreach ($run in "real","mixed","synthetic","control") {
    $out="cohort_v1/${Model}_$run"
    if (Test-Path "$out/results.json") {continue}
    $arm=$run
    $count=300
    if ($run -eq "control") {$arm="real"; $count=150}
    & $Python -u ../../scripts/puncture_v2/classify.py cohort_v1/manifest.csv $out --model $Model --local-model "weights/$Model" --arm $arm --per-class $count --epochs 5 *> "$out.log"
    if ($LASTEXITCODE -ne 0) {throw "Check $out.log"}
}
