import os
import json
import subprocess
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=10, help='Numero de epocas para treinamento')
args = parser.parse_args()

datasets = ['mnist', 'cifar']
frameworks = ['PyTorch', 'TF', 'JAX']

results = {f"{ds}_{metric}": [] for ds in datasets for metric in ['acc', 'train_acc', 'time', 'eps', 'mia_loss_auc', 'mia_conf_auc', 'mia_entr_auc', 'vram']}

for ds in datasets:
    for fw in frameworks:
        for use_dp in [True, False]:
            print(f"Rodando {fw} {'DP' if use_dp else 'Sem DP'} em {ds}...")
            cmd = ['venv/bin/python', 'worker.py', '--framework', fw, '--dataset', ds, '--epochs', str(args.epochs)]
            if use_dp:
                cmd.append('--use_dp')
            
            res = subprocess.run(cmd, capture_output=True, text=True)
            try:
                out_json = res.stdout.strip().split('\n')[-1]
                data = json.loads(out_json)
                
                print(f" -> Concluido: Train Acc {data['train_acc']:.2f}% | Test Acc {data['acc']:.2f}% | Tempo: {data['time']:.2f}s | Loss AUC: {data['mia_loss_auc']:.3f} | Conf AUC: {data['mia_conf_auc']:.3f} | Entr AUC: {data['mia_entr_auc']:.3f}")
                
                results[f'{ds}_acc'].append(data['acc'])
                results[f'{ds}_train_acc'].append(data['train_acc'])
                results[f'{ds}_time'].append(data['time'])
                results[f'{ds}_eps'].append(data['eps'])
                results[f'{ds}_mia_loss_auc'].append(data['mia_loss_auc'])
                results[f'{ds}_mia_conf_auc'].append(data['mia_conf_auc'])
                results[f'{ds}_mia_entr_auc'].append(data['mia_entr_auc'])
                results[f'{ds}_vram'].append(data['vram'])
            except Exception as e:
                print(f"Falha ao processar {fw} {ds}: {e}")
                print("STDOUT:", res.stdout)
                print("STDERR:", res.stderr)
                
with open('real_metrics.json', 'w') as f:
    json.dump(results, f, indent=4)
    
print("Todas as execuções finalizadas. Executando gerador de gráficos...")
os.system('venv/bin/python plot_results.py')
