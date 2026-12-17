# Sample Windows WDDM in an independent run so counter queries do not perturb latency data.
param(
    [Parameter(Mandatory)][string]$Exe,
    [Parameter(Mandatory)][string]$OutputDirectory,
    [string]$Audio = "scratch/5.wav"
)
$ErrorActionPreference = "Stop"
$root = New-Item -ItemType Directory -Path $OutputDirectory
$paths = @('\GPU Process Memory(*)\Dedicated Usage', '\GPU Process Memory(*)\Shared Usage')
$rows = foreach ($device in 'NVIDIA','Intel') {
    foreach ($mode in 'fp16','fp32','int8') {
        if ($device -eq 'NVIDIA' -and $mode -eq 'int8') { continue }
        $key = "$device-$mode"
        $precision = if ($mode -eq 'int8') { 'fp16' } else { $mode }
        $options = @('benchmark','--input',"`"$Audio`"",'--backend','vulkan','--device',$device,
                     '--precision',$precision,'--json','--warmup','5','--iterations','30')
        if ($mode -eq 'int8') { $options += '--intel-int8' }
        $process = Start-Process -FilePath $Exe -ArgumentList $options -PassThru -WindowStyle Hidden `
            -RedirectStandardOutput "$root/$key.json" -RedirectStandardError "$root/$key.err"
        $peakDedicated = $peakShared = $samples = 0
        while (-not $process.HasExited) {
            $counters = (Get-Counter -Counter $paths -ErrorAction SilentlyContinue).CounterSamples |
                Where-Object { $_.InstanceName -like "pid_$($process.Id)_*" -and $_.Status -in 0,1 }
            if ($counters) {
                $samples++
                foreach ($counter in $counters) {
                    if ($counter.Path -like '*dedicated usage') {
                        $peakDedicated = [Math]::Max([double]$peakDedicated, $counter.CookedValue)
                    } elseif ($counter.Path -like '*shared usage') {
                        $peakShared = [Math]::Max([double]$peakShared, $counter.CookedValue)
                    }
                }
            }
            Start-Sleep -Milliseconds 50
        }
        [PSCustomObject]@{
            Device = $key
            ExitCode = $process.ExitCode
            Samples = $samples
            PeakDedicatedBytes = $peakDedicated
            PeakSharedBytes = $peakShared
        }
    }
}
$rows | Export-Csv -NoTypeInformation "$root/wddm.csv"
$rows
if ($rows | Where-Object { $_.ExitCode -ne 0 -or $_.Samples -eq 0 }) { throw "Incomplete WDDM data" }
