"""Flask application; standard-library HTTP fallback for offline environments."""
from pathlib import Path
from html import escape
import math
import pandas as pd, joblib
from features import RAW, NUM, GRADES, engineer
ROOT=Path(__file__).resolve().parent
DEFAULT={'carat':'1.0','cut':'Ideal','color':'G','clarity':'VS2','depth':'61.5','table':'57','x':'6.4','y':'6.4','z':'3.94'}
RANGES={'carat':(.2,5.01),'depth':(43,79),'table':(43,95),'x':(.01,10.74),'y':(.01,11),'z':(.01,8)}

def predict(values):
    data={}; warnings=[]
    for c in RAW:
        v=str(values.get(c,'')).strip()
        if not v:
            data[c]=None; warnings.append(c+' missing'); continue
        if c in GRADES:
            if v not in GRADES[c]: raise ValueError('Invalid grade: '+c)
            data[c]=v
        else:
            try: n=float(v)
            except ValueError: raise ValueError(c+' must be a number')
            if not math.isfinite(n) or n<=0: raise ValueError(c+' must be positive and finite')
            data[c]=n
            if not RANGES[c][0]<=n<=RANGES[c][1]: warnings.append(c+' outside reference range')
    if sum(v is None for v in data.values())>3: raise ValueError('Provide at least six input values for a meaningful prediction.')
    pack=joblib.load(ROOT/'models/model.joblib'); p=float(pack['model'].predict_proba(engineer(pd.DataFrame([data]))) [0,1]); t=pack['threshold']
    return {'score':p,'threshold':t,'model':pack['name'],'action':'Additional appraisal recommended' if p>=t else 'Standard review','warnings':warnings}

def page(values=None, result=None, error=None):
    values=DEFAULT if values is None else values; fields=[]
    for c in RAW:
        v=escape(str(values.get(c,'')),quote=True)
        if c in GRADES:
            choices=['<option value="">Missing / unknown</option>']+[f'<option {"selected" if v==x else ""}>{escape(x)}</option>' for x in GRADES[c]]
            control=f'<select name="{c}">{"".join(choices)}</select>'
        else: control=f'<input name="{c}" type="number" step="any" min="0" value="{v}" placeholder="Unknown">'
        fields.append(f'<label>{escape(c)}{control}</label>')
    answer=''
    if error: answer=f'<section class="error"><strong>Input error:</strong> {escape(str(error))}</section>'
    if result:
        r=result; answer=f'<section><h2>{escape(r["action"])}</h2><p>Estimated high-value probability: <b>{r["score"]:.1%}</b></p><p>Decision threshold: {r["threshold"]:.2f} | Model: {escape(r["model"])}</p><p>{escape("; ".join(r["warnings"])) or "No input warnings."}</p></section>'
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Diamond decision support</title><style>body{{font:16px system-ui;background:#f1f4f7;color:#132a40;margin:0}}main{{max-width:850px;margin:38px auto;padding:24px}}h1{{margin:0}}p{{line-height:1.55}}form,section{{background:white;padding:22px;border:1px solid #ccd7df;border-radius:12px;margin:18px 0}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:16px}}label{{display:flex;flex-direction:column;gap:5px}}input,select,button{{font:inherit;padding:10px;border-radius:6px;border:1px solid #b5c5d2;min-width:0}}button{{background:#164b65;color:white;cursor:pointer;margin-top:20px}}.error{{border-color:#ad4141}}small{{color:#4a6071}}</style><main><small>DATA MINING & MACHINE LEARNING | DECISION SUPPORT</small><h1>Diamond value screening</h1><p>Enter measurements for a previously unseen round-cut diamond. The system recommends additional appraisal if the predicted probability of a historical price of $5,000 or more exceeds the validation-selected threshold.</p><form method="post"><div class="grid">{''.join(fields)}</div><button>Predict and recommend action</button></form>{answer}<p><small>Educational prototype. The sigmoid-calibrated score estimates a class probability for the historical dataset, not a guaranteed price or modern appraisal. Missing inputs and shifted market conditions reduce reliability. A qualified person makes the final decision.</small></p></main></html>'''

def submit(values):
    try: return page(values,predict(values))
    except (ValueError,FileNotFoundError) as e: return page(values,error=e)

try:
    from flask import Flask, request
except ImportError:
    app=None
else:
    app=Flask(__name__)
    @app.route('/',methods=['GET','POST'])
    def home(): return page() if request.method=='GET' else submit(request.form)

def offline_server():
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs
    class Handler(BaseHTTPRequestHandler):
        def respond(self,body):
            payload=body.encode(); self.send_response(200); self.send_header('Content-Type','text/html; charset=utf-8'); self.send_header('Content-Length',str(len(payload))); self.end_headers(); self.wfile.write(payload)
        def do_GET(self): self.respond(page())
        def do_POST(self):
            n=int(self.headers.get('Content-Length','0')); data=parse_qs(self.rfile.read(n).decode(),keep_blank_values=True); self.respond(submit({k:v[0] for k,v in data.items()}))
    print('Offline fallback: http://127.0.0.1:5000',flush=True); ThreadingHTTPServer(('127.0.0.1',5000),Handler).serve_forever()
if __name__=='__main__':
    if app is None: offline_server()
    else: app.run(host='127.0.0.1',port=5000,debug=False)
