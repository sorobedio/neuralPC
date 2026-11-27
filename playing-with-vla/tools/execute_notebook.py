"""Execute these plain-Python notebook cells and save their stdout to the ipynb.

No IPython magics or rich-display code is used in this notebook. This runner
keeps execution possible with only the notebook's numerical dependencies. Jupyter can also
execute the delivered notebook normally.
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import time
import types

path = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
        Path(__file__).resolve().parents[1] / 'srcs/notebooks/pi0_nnx.ipynb')
notebook=json.loads(path.read_text())
module=types.ModuleType('pi0_notebook_execution')
sys.modules[module.__name__]=module
namespace=module.__dict__
count=0
started=time.monotonic()
for cell in notebook['cells']:
    if cell['cell_type']!='code': continue
    count+=1
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(cell['source'],f"{path.name}:cell-{count}",'exec'),namespace)
    cell['execution_count']=count
    cell['outputs']=[]
    if output.getvalue():
        cell['outputs'].append({'output_type':'stream','name':'stdout','text':output.getvalue()})
        print(output.getvalue(),end='')
notebook['metadata']['execution']={'runner':'tools/execute_notebook.py (plain Python code cells)',
                                  'code_cells':count,'seconds':round(time.monotonic()-started,2)}
path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n')
print(f'Executed and saved all {count} code cells.')
