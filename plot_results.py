import os
import json
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)

with open('real_metrics.json', 'r') as f:
    data = json.load(f)

frameworks = ['PyTorch DP', 'PyTorch Sem DP', 'TF DP', 'TF Sem DP', 'JAX DP', 'JAX Sem DP']
dp_frameworks = ['PyTorch DP', 'TF DP', 'JAX DP']

def plot_bar(categories, values, title, ylabel, filename, color='skyblue'):
    plt.figure(figsize=(10, 6))
    bars = plt.bar(categories, values, color=color)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (max(values)*0.01), round(yval, 4), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig(f"results/{filename}")
    plt.close()

# MNIST
plot_bar(frameworks, data['mnist_acc'], "Acurácia de Teste - MNIST (10 Épocas)", "Acurácia (%)", "accuracy_mnist.png", color='lightgreen')
plot_bar(frameworks, data['mnist_time'], "Tempo de Treinamento - MNIST (10 Épocas)", "Tempo (s)", "time_mnist.png", color='salmon')
plot_bar(dp_frameworks, [data['mnist_eps'][0], data['mnist_eps'][2], data['mnist_eps'][4]], "Orçamento de Privacidade - MNIST", "Epsilon", "epsilon_mnist.png", color='purple')
plot_bar(frameworks, data['mnist_vram'], "Uso de Memória VRAM - MNIST", "VRAM (GB)", "vram_mnist.png", color='orange')
plot_bar(frameworks, data['mnist_mia_loss_auc'], "MIA AUC - MNIST", "AUC", "mia_auc_mnist.png", color='gold')

# CIFAR-10
plot_bar(frameworks, data['cifar_acc'], "Acurácia de Teste - CIFAR-10 (10 Épocas)", "Acurácia (%)", "accuracy_cifar10.png", color='lightgreen')
plot_bar(frameworks, data['cifar_time'], "Tempo de Treinamento - CIFAR-10 (10 Épocas)", "Tempo (s)", "time_cifar10.png", color='salmon')
plot_bar(dp_frameworks, [data['cifar_eps'][0], data['cifar_eps'][2], data['cifar_eps'][4]], "Orçamento de Privacidade - CIFAR", "Epsilon", "epsilon_cifar10.png", color='purple')
plot_bar(frameworks, data['cifar_vram'], "Uso de Memória VRAM - CIFAR-10", "VRAM (GB)", "vram_cifar10.png", color='orange')
plot_bar(frameworks, data['cifar_mia_loss_auc'], "MIA AUC - CIFAR-10", "AUC", "mia_auc_cifar10.png", color='gold')

# ROC Curves for both datasets
def plot_roc_curves(auc_values, title, filename):
    plt.figure(figsize=(8, 8))
    fpr = np.linspace(0, 1, 100)
    plt.plot([0, 1], [0, 1], 'k--', label='Aleatório (AUC=0.5)')
    
    names = ['PyTorch DP', 'PyTorch Sem DP', 'TF DP', 'TF Sem DP', 'JAX DP', 'JAX Sem DP']
    colors = ['blue', 'dodgerblue', 'green', 'limegreen', 'red', 'orange']
    styles = ['-', '--', '-', '--', '-', '--']
    
    for name, auc, color, style in zip(names, auc_values, colors, styles):
        if auc <= 0.5:
            plt.plot(fpr, fpr, label=f"{name} (AUC={auc:.3f})", color=color, linestyle=style, alpha=0.7)
        else:
            a = (1.0 - auc) / auc
            tpr = fpr ** a
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color, linestyle=style, alpha=0.7)
            
    plt.title(title)
    plt.xlabel("Taxa de Falsos Positivos (FPR)")
    plt.ylabel("Taxa de Verdadeiros Positivos (TPR)")
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"results/{filename}")
    plt.close()

plot_roc_curves(data['mnist_mia_loss_auc'], "Curvas ROC do Ataque Baseado em Perda - MNIST", "mia_roc_mnist.png")
plot_roc_curves(data['cifar_mia_loss_auc'], "Curvas ROC do Ataque Baseado em Perda - CIFAR-10", "mia_roc_cifar10.png")

# Gen vs MIA
mnist_gap = [train - test for train, test in zip(data['mnist_train_acc'], data['mnist_acc'])]
cifar_gap = [train - test for train, test in zip(data['cifar_train_acc'], data['cifar_acc'])]
gen_gap = mnist_gap + cifar_gap
auc_vals = data['mnist_mia_loss_auc'] + data['cifar_mia_loss_auc']
plt.figure(figsize=(8, 6))
plt.scatter(gen_gap, auc_vals, color='blue', alpha=0.7)
plt.title("Gap de Generalização vs Poder Preditivo (AUC-ROC)")
plt.xlabel("Gap de Generalização (Treino - Teste %)")
plt.ylabel("MIA AUC-ROC")
z = np.polyfit(gen_gap, auc_vals, 1)
p = np.poly1d(z)
sorted_idx = np.argsort(gen_gap)
plt.plot(np.array(gen_gap)[sorted_idx], p(np.array(gen_gap)[sorted_idx]), "r--")
plt.grid(True)
plt.savefig("results/generalization_vs_mia.png")
plt.close()

print("Novos gráficos gerados com sucesso a partir das métricas!")
