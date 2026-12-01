"""HP × GST × GST2 bazında veri hazırlama / bağımsız kümeleme / doğrulama."""
import argparse
from pathlib import Path
import json
import pandas as pd
from kirilimli_kumeleme.runner import DEFAULT,policies,run_frame,verify
from kirilimli_kumeleme.data import synthetic_panel


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare-example');a.add_argument('--source',type=Path,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--config',type=Path,default=DEFAULT)
    a=sub.add_parser('run');a.add_argument('--input',type=Path,required=True);a.add_argument('--output',type=Path);a.add_argument('--config',type=Path,default=DEFAULT);a.add_argument('--profile',choices=['full','technical'])
    a=sub.add_parser('verify');a.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    if args.command=='prepare-example':
        policy,_,_=policies(args.config)
        if args.output.exists():raise FileExistsError(args.output)
        frame=synthetic_panel(args.source,policy);args.output.parent.mkdir(parents=True,exist_ok=True)
        frame.to_csv(args.output,index=False,encoding='utf-8-sig',float_format='%.17g')
        print(json.dumps({'rows':len(frame),'output':str(args.output)},ensure_ascii=False))
    elif args.command=='run':
        from ortak_pipeline import run_scoped
        policy,_,_=policies(args.config,args.profile)
        frame=pd.read_csv(args.input,encoding='utf-8-sig',dtype={col:str for col in list(policy['dimensions'].values())+list(policy['keys'].values())})
        out=run_scoped(frame,args.config,args.output,args.profile)
        print(json.dumps({'path':str(out),'manifest':json.loads((out/'manifest.json').read_text())},ensure_ascii=False))
    else:print(json.dumps(verify(args.run),ensure_ascii=False))


if __name__=='__main__':main()
