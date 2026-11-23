# Creates "NEXUS Robotics Studio" shortcuts on the Desktop and in the Start Menu.
# Run:  powershell -ExecutionPolicy Bypass -File scripts\install_app.ps1
# Remove: delete the two shortcuts (nothing else is installed).
$root = Split-Path -Parent $PSScriptRoot
$launcher = Join-Path $root "app\nexus_app.pyw"
$icon = Join-Path $root "app\nexus.ico"
$pythonw = (Get-Command pythonw -ErrorAction Stop).Source
$shell = New-Object -ComObject WScript.Shell
$variants = @(@{ Name = "NEXUS Robotics Studio"; Args = "`"$launcher`""; Desc = "NEXUS Robotics Studio - reinforcement-learning robot navigation" })
# second shortcut when ROS 2 is set up in WSL (docs/HARDWARE.md section 0): backend runs there, so real robots can connect
$hasRos = $false
try { wsl.exe -d Ubuntu -- test -f /opt/ros/jazzy/setup.bash 2>$null; $hasRos = ($LASTEXITCODE -eq 0) } catch {}
if ($hasRos) { $variants += @{ Name = "NEXUS Robotics Studio (ROS 2)"; Args = "`"$launcher`" --ros2"; Desc = "NEXUS with ROS 2 (WSL) - Hardware Bridge can connect real robots" } }
foreach ($dir in @([Environment]::GetFolderPath("Desktop"), [Environment]::GetFolderPath("Programs"))) {
    foreach ($v in $variants) {
        $lnk = $shell.CreateShortcut((Join-Path $dir "$($v.Name).lnk"))
        $lnk.TargetPath = $pythonw
        $lnk.Arguments = $v.Args
        $lnk.WorkingDirectory = $root
        $lnk.IconLocation = "$icon,0"
        $lnk.Description = $v.Desc
        $lnk.Save()
        Write-Output "Created $($lnk.FullName)"
    }
}
