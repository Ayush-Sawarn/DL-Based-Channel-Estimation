param(
    [int]$Epochs = 100,
    [int]$BatchSize = 128,
    [double]$LearningRate = 0.001,
    [int]$Seed = 2025,
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "python was not found. Activate the project environment in this terminal first."
}

$LogDirectory = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Path $LogDirectory -Force | Out-Null

$Experiments = @(
    @{ Pilots = 24; Data = "data/matlab_epa7_24pilots"; Output = "runs/baselines/channelnet_24_seed2025" },
    @{ Pilots = 48; Data = "data/matlab_epa7_48pilots"; Output = "runs/baselines/channelnet_48_seed2025" }
)

foreach ($Experiment in $Experiments) {
    $Pilots = $Experiment.Pilots
    $LogFile = Join-Path $LogDirectory "channelnet_${Pilots}_seed${Seed}.log"

    Write-Host "Starting ChannelNet training: $Pilots pilots"
    Write-Host "Dataset: $($Experiment.Data)"
    Write-Host "Output:  $($Experiment.Output)"
    Write-Host "Log:     $LogFile"

    & python train_baseline.py `
        --model channelnet `
        --pilots $Pilots `
        --data-dir $Experiment.Data `
        --epochs $Epochs `
        --batch-size $BatchSize `
        --learning-rate $LearningRate `
        --seed $Seed `
        --device $Device `
        --output $Experiment.Output 2>&1 | Tee-Object -FilePath $LogFile

    $TrainingExitCode = $LASTEXITCODE
    if ($TrainingExitCode -ne 0) {
        throw "ChannelNet $Pilots-pilot training failed with exit code $TrainingExitCode. See $LogFile"
    }

    Write-Host "Finished ChannelNet training: $Pilots pilots"
}

Write-Host "Both ChannelNet pilot-budget runs completed successfully."
