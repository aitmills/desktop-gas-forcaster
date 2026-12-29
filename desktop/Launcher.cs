using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

namespace UnifiedDemandWorkbench
{
    internal static class Launcher
    {
        [STAThread]
        private static void Main()
        {
            try
            {
                string root = AppDomain.CurrentDomain.BaseDirectory;
                string runtime = Path.Combine(root, "tools", "python", "pythonw.exe");
                string script = Path.Combine(root, "launch.pyw");
                if (!File.Exists(runtime) || !File.Exists(script))
                    throw new FileNotFoundException("The Python desktop runtime is missing. Run Workbench Setup again.");

                Process.Start(new ProcessStartInfo
                {
                    FileName = runtime,
                    Arguments = "-B \"" + script + "\"",
                    WorkingDirectory = root,
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
            }
            catch (Exception error)
            {
                MessageBox.Show(error.Message, "Unified Demand Workbench", MessageBoxButtons.OK, MessageBoxIcon.Error);
            }
        }
    }
}
