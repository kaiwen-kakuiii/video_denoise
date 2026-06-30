import sys, os
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

default_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~')
suggested   = sys.argv[2] if len(sys.argv) > 2 else 'output_denoised.mp4'

import tkinter as tk
from tkinter import filedialog

root = tk.Tk()
root.withdraw()
root.wm_attributes('-topmost', True)
path = filedialog.asksaveasfilename(
    parent=root,
    initialdir=default_dir,
    initialfile=suggested,
    defaultextension='.mp4',
    filetypes=[('MP4 Video', '*.mp4'), ('MKV Video', '*.mkv'), ('All Files', '*.*')],
    title='Save denoised video as...'
)
root.destroy()
if path:
    print(path)
