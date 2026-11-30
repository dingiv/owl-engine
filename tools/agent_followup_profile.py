#!/usr/bin/env python3
"""Long-context agent follow-up benchmark with per-turn CUPTI epoch capture."""
from __future__ import annotations
import argparse, json, os, random, signal, subprocess, sys, time, urllib.request, urllib.error
from pathlib import Path

OWL = Path(__file__).resolve().parents[1]

def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'content-type':'application/json'})
    t0=time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d=json.load(r)
    return d, time.time()-t0

def get(url, timeout=120):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)

def wait_health(port, proc, log, timeout=120):
    for i in range(timeout):
        if proc.poll() is not None:
            print(log.read_text(errors='replace')[-4000:], file=sys.stderr)
            raise RuntimeError(f'server exited {proc.returncode}')
        try:
            h=get(f'http://127.0.0.1:{port}/health', 2)
            if h.get('ok'):
                return i
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError('health timeout')

def make_context(target_tokens, port, model):
    rnd=random.Random(20261130)
    services=['gateway','billing','search','catalog','auth','notify','scheduler','ingest','render','cache']
    nodes=['node-a1','node-a2','node-b1','node-b2','node-c1','node-c2','node-d1','node-d2']
    line="第{i:06d}条巡检：服务{s}在节点{n}的延迟{p}ms，错误率{e}%，状态{st}。\n"
    sample=''.join(line.format(i=i,s=services[i%len(services)],n=nodes[i%len(nodes)],p=20+(i*17)%180,e=(i*7)%100/100,st='正常' if i%11 else '观察') for i in range(100))
    cnt=post(f'http://127.0.0.1:{port}/tokenize', {'model':model,'prompt':sample,'mode':'chat'}, 120)[0]['count']
    per=cnt/100.0
    n=max(1,int(round(target_tokens/per)))
    print(f'[ctx] sample100={cnt} per_line={per:.2f} lines={n}', flush=True)
    lines=[]
    for i in range(n):
        lines.append(line.format(i=i,s=services[i%len(services)],n=nodes[i%len(nodes)],p=20+(i*17)%180,e=(i*7)%100/100,st='正常' if i%11 else '观察'))
    facts=[
        (0.05, '部署代号：ORION-17。\n'),
        (0.25, '主数据库端口：7432。\n'),
        (0.50, '缓存 TTL：37 分钟。\n'),
        (0.75, '告警阈值：0.82。\n'),
        (0.95, '当班负责人：林工。\n'),
    ]
    for frac,fact in facts:
        lines.insert(min(len(lines), int(len(lines)*frac)), fact)
    text=''.join(lines)
    # calibrate with chat wrapper, adjust by lines if far
    for _ in range(3):
        c=post(f'http://127.0.0.1:{port}/tokenize', {'model':model,'prompt':text,'mode':'chat'}, 180)[0]['count']
        print(f'[ctx] actual≈{c} target={target_tokens}', flush=True)
        if abs(c-target_tokens) <= 300:
            break
        delta=int(round((target_tokens-c)/per))
        if delta>0:
            lines.extend([line.format(i=len(lines)+j,s='gateway',n='node-a1',p=30,e=0.01,st='正常') for j in range(delta)])
        else:
            # remove non-fact lines from the tail
            removed=0
            while removed < -delta and lines:
                x=lines.pop()
                if '：' not in x or not any(k in x for k in ('部署代号','主数据库端口','缓存 TTL','告警阈值','当班负责人')):
                    removed+=1
        text=''.join(lines)
    return text

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--profile', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--ctx', type=int, required=True)
    ap.add_argument('--turns', type=int, default=5)
    ap.add_argument('--port', type=int, default=8137)
    ap.add_argument('--out', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--perf-level', default='gpu')
    ap.add_argument('--no-server', action='store_true')
    ap.add_argument('--timeout', type=int, default=1800)
    ap.add_argument('--max-ctx', type=int, default=None)
    ap.add_argument('--server-set', action='append', default=[])
    ap.add_argument('--ignore-eos', action='store_true')
    args=ap.parse_args()
    outdir=Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    log=Path(args.log)
    proc=None
    if not args.no_server:
        log.write_text('')
        lf=open(log,'wb')
        env=os.environ.copy()
        cmd=[str(OWL/'target/release/server'), '-p', args.profile,
             '--log-level','info','--perf-level',args.perf_level]
        if args.max_ctx:
            cmd += ['--set', f'runtime.max_context_length={args.max_ctx}']
        for kv in args.server_set:
            cmd += ['--set', kv]
        proc=subprocess.Popen(cmd,
                              cwd=str(OWL), stdout=lf, stderr=subprocess.STDOUT,
                              start_new_session=True)
        print(f'[server] pid={proc.pid} log={log}', flush=True)
        wait_health(args.port, proc, log)
        print('[server] health ok', flush=True)
    else:
        wait_health(args.port, type('P',(),{'poll':lambda self:None})(), log)
    try:
        # warmup, separate session
        try:
            post(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                 {'model':args.model,'messages':[{'role':'user','content':'1+1等于几？只回答数字。'}],
                  'max_tokens':8,'stream':False,'reasoning_effort':'none','session':'warmup-followup'}, 120)
        except Exception as e:
            print('[warmup] failed', e, flush=True)
        time.sleep(0.5)
        ctx=make_context(args.ctx, args.port, args.model)
        (outdir/'context.txt').write_text(ctx)

        facts=[('部署代号','ORION-17'),('主数据库端口','7432'),('缓存 TTL','37 分钟'),('告警阈值','0.82'),('当班负责人','林工')]
        questions=[
            '部署代号是什么？请先给结论，再用不超过 80 字说明依据。',
            '主数据库端口是多少？请先给结论，再用不超过 80 字说明依据。',
            '缓存 TTL 是多少？请先给结论，再用不超过 80 字说明依据。',
            '告警阈值是多少？请先给结论，再用不超过 80 字说明依据。',
            '当班负责人是谁？请先给结论，再用不超过 80 字说明依据。',
        ]
        session=f'followup-{args.model}-{args.ctx}-{time.time_ns()}'
        messages=[{'role':'system','content':'你是运维助手。只依据用户提供的巡检记录回答；不确定时明确说不知道。'},
                  {'role':'user','content':ctx+'\n\n问题：'+questions[0]}]
        rows=[]
        for ti in range(min(args.turns, len(questions))):
            q=questions[ti]
            if ti>0:
                messages.append({'role':'user','content':q})
            body={'model':args.model,'messages':messages,'max_tokens':160,'stream':False,
                  'reasoning_effort':'none','temperature':0.0,'top_p':1.0,'session':session,
                  'ignore_eos':args.ignore_eos}
            t0=time.time()
            d,wall=post(f'http://127.0.0.1:{args.port}/v1/chat/completions', body, args.timeout)
            time.sleep(0.6)
            ag=get(f'http://127.0.0.1:{args.port}/debug/agent')
            t=ag['turns'][-1]
            u=t.get('usage') or {}; o=t.get('outcome') or {}
            msg=d['choices'][0].get('message') or {}
            content=msg.get('content') or msg.get('reasoning_content') or ''
            # save raw epoch views
            for name,path in [
                ('perf_all','/debug/perf/epoch/json'),
                ('perf_gpu_kern','/debug/perf/epoch/json/gpu.kern'),
                ('perf_gpu_graph','/debug/perf/epoch/json/gpu.graph'),
                ('perf_spec','/debug/perf/epoch/json/spec'),
                ('perf_phase','/debug/perf/epoch/json/engine.phase'),
            ]:
                try:
                    (outdir/f't{ti}_{name}.json').write_text(json.dumps(get(f'http://127.0.0.1:{args.port}{path}'), ensure_ascii=False))
                except Exception as e:
                    print(f'[perf] t{ti} {name} failed: {e}', flush=True)
            row={'turn':ti,'prompt':u.get('prompt_tokens'),'cached':u.get('cached_tokens'),
                 'completion':u.get('completion_tokens'),'reasoning':u.get('reasoning_tokens'),
                 'wall_s':round(wall,3),'ttft_ms':o.get('ttft_ms'),'prefill_ms':o.get('prefill_ms'),
                 'prefill_tps':o.get('prefill_tps'),'decode_ms':o.get('decode_ms'),
                 'decode_tps':o.get('decode_tps'),'spec_rounds':o.get('spec_rounds'),
                 'spec_accepted':o.get('spec_accepted'),'spec_al':o.get('spec_al'),
                 'content':content,'answer_ok':facts[ti][1] in content,
                 'cached_pct': (100.0*u.get('cached_tokens',0)/u.get('prompt_tokens',1)) if u.get('prompt_tokens') else 0}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            # append assistant answer (raw) for next turn
            messages.append({'role':'assistant','content':content})
        (outdir/'rows.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
        (outdir/'session.txt').write_text(session)
        print(f'[done] {outdir}', flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(30):
                if proc.poll() is not None: break
                time.sleep(0.5)
            if proc.poll() is None:
                try: os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError: pass
            print('[server] stopped', flush=True)

if __name__=='__main__':
    main()
