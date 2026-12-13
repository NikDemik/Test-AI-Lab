using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

static class Portable {
    [STAThread]
    static void Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        try {
            var start = new ProcessStartInfo(Path.Combine(root, @"runtime\pythonw.exe"),
                "-E -s -B -X utf8 \"" + Path.Combine(root, "launcher.py") + "\"");
            start.WorkingDirectory = root;
            start.UseShellExecute = false;
            start.EnvironmentVariables.Remove("PYTHONHOME");
            start.EnvironmentVariables.Remove("PYTHONPATH");
            Process.Start(start);
        } catch (Exception ex) {
            MessageBox.Show(ex.Message, "Test AI Lab", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
