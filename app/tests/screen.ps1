# Tries the app on the real screen of a Windows computer, with stand_in.onnx instead of the network:
#   powershell -File tests/screen.ps1 PROGRAM
# It shows two pictures, presses the hotkey, looks at the screen, moves the pictures and looks again.
param([string]$Program)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
Add-Type -ReferencedAssemblies System.Drawing @"
using System; using System.Drawing; using System.Drawing.Imaging; using System.Runtime.InteropServices;
public static class Screen2 {
  [DllImport("user32.dll")] public static extern void keybd_event(byte key, byte scan, uint flags, UIntPtr extra);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  static int[] Pixels(Bitmap b) {
    var d = b.LockBits(new Rectangle(0, 0, b.Width, b.Height), ImageLockMode.ReadWrite, PixelFormat.Format32bppRgb);
    var p = new int[b.Width * b.Height]; Marshal.Copy(d.Scan0, p, 0, p.Length); b.UnlockBits(d); return p;
  }
  public static Bitmap Noise(int w, int h, int seed) {
    var b = new Bitmap(w, h, PixelFormat.Format32bppRgb); var r = new Random(seed); var p = new int[w * h];
    for (int i = 0; i < p.Length; i++) p[i] = (40 + r.Next(180)) << 16 | (40 + r.Next(180)) << 8 | (40 + r.Next(180));
    var d = b.LockBits(new Rectangle(0, 0, w, h), ImageLockMode.WriteOnly, PixelFormat.Format32bppRgb);
    Marshal.Copy(p, 0, d.Scan0, p.Length); b.UnlockBits(d); return b;
  }
  /// Share of black pixels, and number of pixels in the colour of an "AI" box.
  public static double[] Look(Bitmap b) {
    int black = 0, box = 0; var p = Pixels(b);
    foreach (int v in p) { int c = v & 0xffffff; if (c == 0) black++; if (c == 0xd6303e) box++; }
    return new double[] { (double)black / p.Length, box };
  }
}
"@
[Screen2]::SetProcessDPIAware() | Out-Null
function Wait([double]$seconds) {
  $end = (Get-Date).AddSeconds($seconds)
  while ((Get-Date) -lt $end) { [System.Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 20 }
}
function Shot([string]$name) {
  $area = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
  $b = New-Object System.Drawing.Bitmap $area.Width, $area.Height
  $g = [System.Drawing.Graphics]::FromImage($b); $g.CopyFromScreen(0, 0, 0, 0, $b.Size); $g.Dispose()
  $b.Save("$PWD/$name.png"); $b
}
function Cpu([double]$seconds) {
  $a = (Get-Process -Id $app.Id).TotalProcessorTime.TotalSeconds; Wait $seconds
  $b = (Get-Process -Id $app.Id).TotalProcessorTime.TotalSeconds; [math]::Round(100 * ($b - $a) / $seconds, 1)
}
function Press { foreach ($k in 0x11, 0x10, 0x44) { [Screen2]::keybd_event($k, 0, 0, [UIntPtr]::Zero) }
  foreach ($k in 0x44, 0x10, 0x11) { [Screen2]::keybd_event($k, 0, 2, [UIntPtr]::Zero) } }

$page = New-Object System.Windows.Forms.Form
$page.FormBorderStyle = "None"; $page.StartPosition = "Manual"; $page.WindowState = "Maximized"; $page.BackColor = "WhiteSmoke"
$page.Bounds = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
# The second one lies partly under the app's own window, which must not change its box.
$pictures = foreach ($i in 0, 1) {
  $p = New-Object System.Windows.Forms.PictureBox
  $p.Image = [Screen2]::Noise(300, 260, $i + 1); $p.SetBounds($(if ($i) { $page.Width - 360 } else { 60 }), $(if ($i) { 100 } else { 260 }), 300, 260); $page.Controls.Add($p); $p
}
$page.Show(); Wait 1
$app = Start-Process $Program -ArgumentList "--model", "$PSScriptRoot/stand_in.onnx" -PassThru; Wait 8
$waiting = Cpu 5; $before = [Screen2]::Look((Shot "before"))
Press; Wait 3; $shown = [Screen2]::Look((Shot "shown")); $watching = Cpu 5; $still = [Screen2]::Look((Shot "still"))
foreach ($p in $pictures) { $p.Top += 80 }; Wait 2; $moved = [Screen2]::Look((Shot "moved")); $after = Cpu 5
$alive = -not $app.HasExited; if ($alive) { Stop-Process -Id $app.Id }
$report = "CPU, % of one core: waiting $waiting, boxes shown $watching, after $after. " +
  "Black share of the screen: $([math]::Round($before[0], 3)), $([math]::Round($shown[0], 3)). " +
  "Box pixels: before $($before[1]), shown $($shown[1]), 5 s later $($still[1]), after moving $($moved[1]). Alive: $alive"
Write-Output "::notice title=Screen test::$report"
$ok = $alive -and $before[1] -eq 0 -and $shown[1] -gt 8000 -and $still[1] -gt 8000 -and $moved[1] -eq 0 -and
  $shown[0] -lt $before[0] + 0.05 -and $waiting -lt 5 -and $after -lt 5
if (-not $ok) { Write-Output "::error title=Screen test::It does not behave as it should."; exit 1 }
