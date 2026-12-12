"""Foreground console client: tokenization/display only; native Strata computes every model operation."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
from tools.strata_tokenizer import Tokenizer
from tools.gguf_reader import GGUFFile
from serve.frontend import ChatTemplate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--prompt', help='One request, then unload/exit; omit for interactive console')
    parser.add_argument('--max-new', type=int, default=1024)
    parser.add_argument('--temperature', type=float, default=0, help='Default0 matches the validated greedy preset')
    args = parser.parse_args()
    if args.max_new < 1 or args.temperature < 0: parser.error('invalid output budget or temperature')
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    native_args = list(cfg['args'])
    model = Path(native_args[native_args.index('--model') + 1])
    if not model.is_file() or not Path(cfg['exe']).is_file():
        raise FileNotFoundError('Model or native executable is missing; check the configuration/build')
    metadata = GGUFFile(model).metadata
    tokenizer = Tokenizer.from_gguf(model)
    env = os.environ.copy()
    env.update(cfg.get('env', {}))
    env['PYTHONUTF8'] = '1'
    cuda_bin = cfg.get('cuda_bin')
    if cuda_bin: env['PATH'] = str(cuda_bin) + os.pathsep + env.get('PATH', '')
    print('Strata native console (independent requests). /quit exits and unloads the model.', flush=True)
    with tempfile.TemporaryDirectory(prefix='strata-native-chat-') as work:
        template_path = Path(work) / 'chat_template.jinja'
        template_path.write_text(metadata['tokenizer.chat_template'], encoding='utf-8')
        template = ChatTemplate(template_path)
        process = subprocess.Popen([cfg['exe'], '--serve', *native_args], cwd=cfg.get('cwd'), env=env,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                   encoding='utf-8', bufsize=1) # stderr stays visible in the same console
        try:
            for line in process.stdout:
                if line.startswith('INFO '): print(line.strip(), flush=True)
                if line.startswith('READY '): break
            else: raise RuntimeError(f'Native engine exited before READY ({process.wait()})')
            while True:
                prompt = args.prompt if args.prompt is not None else input('\nYou: ')
                if prompt.strip() == '/quit': break
                if not prompt.strip(): continue
                rendered = template.render([{'role':'user','content':prompt}], enable_thinking=False,
                                           bos_token='<bos>')
                tokens = tokenizer.encode(rendered, parse_special=True)
                context = int(native_args[native_args.index('--max-context') + 1])
                if len(tokens) + args.max_new > context:
                    print(f'Input/output budget exceeds context {context}. Shorten input or --max-new.')
                    if args.prompt is not None: return 2
                    continue
                process.stdin.write(f'GEN {args.max_new} temperature={args.temperature} seed=123 '
                                    + ','.join(map(str,tokens)) + '\n')
                process.stdin.flush()
                generated = []
                printed = ''
                print('\nStrata: ', end='', flush=True)
                complete = False
                for line in process.stdout:
                    if line.startswith('T '):
                        generated.append(int(line.split()[1]))
                        decoded = tokenizer.decode(generated, errors='ignore')
                        if decoded.startswith(printed):
                            print(decoded[len(printed):], end='', flush=True)
                            printed = decoded
                    elif line.startswith('PP '):
                        fields = line.split()
                        print(f'\n[prefill {fields[1]}/{fields[2]}]', flush=True)
                    elif line.startswith('ERR '): raise RuntimeError(line.strip())
                    elif line.startswith('DONE '):
                        f = line.split()
                        n, pp, pp_ms, dec_ms, reused = int(f[1]), int(f[2]), float(f[3]), float(f[4]), int(f[8])
                        print(f'\n\nPrefill {(pp-reused)*1000/max(pp_ms,1e-9):.2f} t/s; '
                              f'decode {n*1000/max(dec_ms,1e-9):.2f} t/s; {n} output tokens.', flush=True)
                        complete = True
                        break
                if not complete: raise RuntimeError('Native engine exited during generation')
                if args.prompt is not None: break
            process.stdin.write('QUIT\n')
            process.stdin.flush()
            return process.wait(timeout=30)
        finally:
            if process.poll() is None:
                try:
                    process.stdin.write('QUIT\n'); process.stdin.flush()
                    process.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    process.kill(); process.wait(timeout=15)


if __name__ == '__main__':
    try: sys.exit(main())
    except (KeyboardInterrupt, EOFError): sys.exit(130)
    except Exception as error:
        print(f'Error: {error}', file=sys.stderr)
        sys.exit(1)
