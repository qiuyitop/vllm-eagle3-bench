#!/usr/bin/env python3
"""Build a CSV summary from the archived vLLM benchmark JSON files."""
import csv, json, math, re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'raw'/'week1_results_20260907'/'week1_results'
OUT=ROOT/'derived'/'benchmark_summary.csv'
FIELDS=['source_file','run_timestamp','dataset','k','temperature','max_concurrency','num_prompts','completed','failed','duration_s','input_tokens','output_tokens','request_throughput_req_s','output_throughput_tok_s','total_throughput_tok_s','mean_ttft_ms','median_ttft_ms','p99_ttft_ms','mean_tpot_ms','p99_tpot_ms','acceptance_rate_pct','acceptance_length','position0_acceptance_pct','position1_acceptance_pct','position2_acceptance_pct','quality_note']
def percentile(a,p):
 if not a:return ''
 x=sorted(map(float,a)); q=(len(x)-1)*p; lo=math.floor(q); hi=math.ceil(q)
 return (x[lo]+(x[hi]-x[lo])*(q-lo))*1000
def metric(d,key,array,p): return d[key] if d.get(key) is not None else percentile(d.get(array,[]),p)
rows=[]
for path in sorted(SRC.glob('*.json')):
 if 'checkpoint' in path.name or path.name.startswith('replay_'): continue
 try:d=json.loads(path.read_text(encoding='utf-8'))
 except (OSError,json.JSONDecodeError):continue
 if not isinstance(d,dict) or 'output_throughput' not in d:continue
 m=re.match(r'(.+)_k(\d+)_t(07|0)_c(\d+)$',path.stem)
 pos=d.get('spec_decode_per_position_acceptance_rates',[]) or []
 note='Flagged in source notes: exclude from high-temperature TTFT/throughput conclusions; acceptance may be retained for reference.' if path.stem=='mtbench_k3_t07_c16' else ''
 row=dict(source_file=path.relative_to(ROOT).as_posix(),run_timestamp=d.get('date',''),dataset=m.group(1) if m else path.stem,k=int(m.group(2)) if m else '',temperature=(0.7 if m and m.group(3)=='07' else 0 if m else ''),max_concurrency=d.get('max_concurrency',''),num_prompts=d.get('num_prompts',''),completed=d.get('completed',''),failed=d.get('failed',''),duration_s=d.get('duration',''),input_tokens=d.get('total_input_tokens',''),output_tokens=d.get('total_output_tokens',''),request_throughput_req_s=d.get('request_throughput',''),output_throughput_tok_s=d.get('output_throughput',''),total_throughput_tok_s=d.get('total_token_throughput',''),mean_ttft_ms=metric(d,'mean_ttft_ms','ttfts',.5),median_ttft_ms=metric(d,'median_ttft_ms','ttfts',.5),p99_ttft_ms=metric(d,'p99_ttft_ms','ttfts',.99),mean_tpot_ms=metric(d,'mean_tpot_ms','itls',.5),p99_tpot_ms=metric(d,'p99_tpot_ms','itls',.99),acceptance_rate_pct=d.get('spec_decode_acceptance_rate',''),acceptance_length=d.get('spec_decode_acceptance_length',''),position0_acceptance_pct=pos[0]*100 if len(pos)>0 else '',position1_acceptance_pct=pos[1]*100 if len(pos)>1 else '',position2_acceptance_pct=pos[2]*100 if len(pos)>2 else '',quality_note=note)
 rows.append(row)
with OUT.open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
print(f'Wrote {len(rows)} rows: {OUT}')
