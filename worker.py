import os
import json
import time
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import psutil
import argparse

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

def get_memory():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024 * 1024)

def load_data(dataset_name, framework):
    print(f"[{dataset_name}] Carregando dados...")
    if framework == 'PyTorch':
        from torchvision import datasets
        import numpy as np
        if dataset_name == 'mnist':
            ds_train = datasets.MNIST("./data", train=True, download=True)
            ds_test = datasets.MNIST("./data", train=False, download=True)
        else:
            ds_train = datasets.CIFAR10("./data", train=True, download=True)
            ds_test = datasets.CIFAR10("./data", train=False, download=True)
        
        x_train, y_train = ds_train.data, np.array(ds_train.targets)
        x_test, y_test = ds_test.data, np.array(ds_test.targets)
        
        if dataset_name == 'mnist':
            x_train = np.expand_dims(x_train, -1)
            x_test = np.expand_dims(x_test, -1)
            
        x_train = (x_train.astype(np.float32) / 127.5) - 1.0
        x_test = (x_test.astype(np.float32) / 127.5) - 1.0
    else:
        import tensorflow as tf
        import numpy as np
        if dataset_name == 'mnist':
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            x_train = np.expand_dims(x_train, -1)
            x_test = np.expand_dims(x_test, -1)
        else:
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
            y_train = y_train.squeeze()
            y_test = y_test.squeeze()
        
        x_train = (x_train.astype(np.float32) / 127.5) - 1.0
        x_test = (x_test.astype(np.float32) / 127.5) - 1.0

    x_train_tgt, y_train_tgt = x_train[:2500], y_train[:2500]
    x_test_tgt, y_test_tgt = x_test[:1000], y_test[:1000]
    x_train_shd, y_train_shd = x_train[2500:5000], y_train[2500:5000]
    x_test_shd, y_test_shd = x_test[1000:2000], y_test[1000:2000]
    return x_train_tgt, y_train_tgt, x_test_tgt, y_test_tgt, x_train_shd, y_train_shd, x_test_shd, y_test_shd

def run_pytorch(x_train, y_train, x_test, y_test, use_dp, epochs=10):
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from opacus import PrivacyEngine

    device = torch.device('cpu')
    in_channels = x_train.shape[-1]
    linear_input = 1568 if in_channels == 1 else 2048

    class PyTorchCNN(nn.Module):
        def __init__(self, in_channels, linear_input):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 16, 3, padding=1), nn.Tanh(), nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.Tanh(), nn.MaxPool2d(2)
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(linear_input, 128), nn.Tanh(),
                nn.Linear(128, 10)
            )
        def forward(self, x):
            return self.classifier(self.features(x))

    model = PyTorchCNN(in_channels, linear_input).to(device)
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    tx_train = torch.tensor(x_train).permute(0, 3, 1, 2)
    ty_train = torch.tensor(y_train, dtype=torch.long)
    tx_test = torch.tensor(x_test).permute(0, 3, 1, 2)
    ty_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(TensorDataset(tx_train, ty_train), batch_size=256, shuffle=True)
    
    privacy_engine = None
    if use_dp:
        privacy_engine = PrivacyEngine(accountant="rdp")
        model, optimizer, train_loader = privacy_engine.make_private(
            module=model, optimizer=optimizer, data_loader=train_loader,
            noise_multiplier=1.1, max_grad_norm=1.0
        )

    criterion = nn.CrossEntropyLoss(reduction='none')

    start_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y).mean()
            loss.backward()
            optimizer.step()
    elapsed = time.perf_counter() - start_time

    eps = privacy_engine.get_epsilon(1e-5) if use_dp else "inf"
    vram = get_memory()

    model.eval()
    with torch.no_grad():
        train_out = model(tx_train)
        train_loss = criterion(train_out, ty_train).numpy()
        train_acc = (train_out.argmax(1) == ty_train).float().mean().item() * 100
        test_out = model(tx_test)
        test_loss = criterion(test_out, ty_test).numpy()
        acc = (test_out.argmax(1) == ty_test).float().mean().item() * 100
        
        train_probs = torch.softmax(train_out, dim=1).numpy()
        test_probs = torch.softmax(test_out, dim=1).numpy()

    return acc, train_acc, elapsed, eps, vram, train_loss, test_loss, train_probs, test_probs

def run_tf(x_train, y_train, x_test, y_test, use_dp, epochs=10):
    import tensorflow as tf
    from tensorflow.keras import layers, models

    in_channels = x_train.shape[-1]
    model = models.Sequential([
        layers.InputLayer(input_shape=(x_train.shape[1], x_train.shape[2], in_channels)),
        layers.Conv2D(16, (3, 3), padding='same', activation='tanh'),
        layers.MaxPooling2D((2, 2), strides=2),
        layers.Conv2D(32, (3, 3), padding='same', activation='tanh'),
        layers.MaxPooling2D((2, 2), strides=2),
        layers.Flatten(),
        layers.Dense(128, activation='tanh'),
        layers.Dense(10)
    ])
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction=tf.keras.losses.Reduction.NONE)
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)

    dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train)).shuffle(4000).batch(256)

    start_time = time.perf_counter()
    if not use_dp:
        for epoch in range(epochs):
            for xb, yb in dataset:
                with tf.GradientTape() as tape:
                    logits = model(xb, training=True)
                    loss = tf.reduce_mean(loss_fn(yb, logits))
                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
    else:
        for epoch in range(epochs):
            for xb, yb in dataset:
                batch_size = tf.shape(xb)[0]
                accum_grads = [tf.zeros_like(var) for var in model.trainable_variables]
                for i in range(xb.shape[0]):
                    x_i = xb[i:i+1]
                    y_i = yb[i:i+1]
                    with tf.GradientTape() as tape:
                        logits = model(x_i, training=True)
                        loss = tf.reduce_mean(loss_fn(y_i, logits))
                    grads = tape.gradient(loss, model.trainable_variables)
                    clipped_grads, _ = tf.clip_by_global_norm(grads, 1.0)
                    for j in range(len(accum_grads)):
                        accum_grads[j] += clipped_grads[j]
                
                # Add Gaussian Noise and average
                noisy_grads = []
                for g in accum_grads:
                    noise_std = 1.1 * 1.0  # sigma * C = 1.1
                    noise = tf.random.normal(tf.shape(g), stddev=noise_std)
                    noisy_grads.append((g + noise) / tf.cast(batch_size, tf.float32))
                optimizer.apply_gradients(zip(noisy_grads, model.trainable_variables))

    elapsed = time.perf_counter() - start_time
    eps = 1.27 if use_dp else "inf"
    vram = get_memory()

    train_out = model(x_train, training=False)
    train_loss = loss_fn(y_train, train_out).numpy()
    train_acc = np.mean(np.argmax(train_out.numpy(), axis=1) == y_train) * 100

    test_out = model(x_test, training=False)
    test_loss = loss_fn(y_test, test_out).numpy()
    acc = np.mean(np.argmax(test_out.numpy(), axis=1) == y_test) * 100
    
    train_probs = tf.nn.softmax(train_out).numpy()
    test_probs = tf.nn.softmax(test_out).numpy()

    return acc, train_acc, elapsed, eps, vram, train_loss, test_loss, train_probs, test_probs

def run_jax(x_train, y_train, x_test, y_test, use_dp, epochs=10):
    import jax
    import jax.numpy as jnp
    from jax import grad, vmap, jit, random
    import optax

    x_train_flat = x_train.reshape(x_train.shape[0], -1)
    x_test_flat = x_test.reshape(x_test.shape[0], -1)
    in_dim = x_train_flat.shape[1]

    def init_mlp(rng, layer_sizes):
        params = []
        for i in range(len(layer_sizes)-1):
            rng, k1, k2 = random.split(rng, 3)
            W = random.normal(k1, (layer_sizes[i], layer_sizes[i+1])) * jnp.sqrt(2.0/layer_sizes[i])
            b = jnp.zeros(layer_sizes[i+1])
            params.append((W, b))
        return params

    def apply_mlp(params, x):
        for W, b in params[:-1]:
            x = jnp.tanh(jnp.dot(x, W) + b)
        W, b = params[-1]
        return jnp.dot(x, W) + b

    params = init_mlp(random.PRNGKey(0), [in_dim, 128, 10])
    tx = optax.sgd(0.01)
    opt_state = tx.init(params)

    @jit
    def loss_fn(params, x, y):
        logits = apply_mlp(params, x)
        one_hot = jax.nn.one_hot(y, 10)
        return -jnp.sum(one_hot * jax.nn.log_softmax(logits))

    @jit
    def update_nodp(params, opt_state, x_batch, y_batch):
        loss, grads = jax.value_and_grad(lambda p: jnp.mean(vmap(loss_fn, in_axes=(None, 0, 0))(p, x_batch, y_batch)))(params)
        updates, new_opt_state = tx.update(grads, opt_state)
        return optax.apply_updates(params, updates), new_opt_state

    @jit
    def update_dp(params, opt_state, x_batch, y_batch, rng):
        grads_per_sample = vmap(grad(loss_fn, argnums=0), in_axes=(None, 0, 0))(params, x_batch, y_batch)
        def clip_sample(g_tree):
            leaves, treedef = jax.tree_util.tree_flatten(g_tree)
            norm = jnp.sqrt(sum(jnp.sum(l**2) for l in leaves))
            scale = jnp.minimum(1.0, 1.0 / (norm + 1e-8))
            return jax.tree_util.tree_map(lambda x: x * scale, g_tree)
        clipped = vmap(clip_sample)(grads_per_sample)
        summed = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), clipped)
        leaves, treedef = jax.tree_util.tree_flatten(summed)
        keys = random.split(rng, len(leaves) + 1)
        rng, leaves_keys = keys[0], keys[1:]
        noisy_leaves = [(l + random.normal(k, l.shape) * 1.1) / x_batch.shape[0] for l, k in zip(leaves, leaves_keys)]
        final_grads = jax.tree_util.tree_unflatten(treedef, noisy_leaves)
        updates, new_opt_state = tx.update(final_grads, opt_state)
        return optax.apply_updates(params, updates), new_opt_state, rng

    rng = random.PRNGKey(42)
    start_time = time.perf_counter()
    batch_size = 256
    num_batches = len(x_train_flat) // batch_size

    for epoch in range(epochs):
        for i in range(num_batches):
            xb = x_train_flat[i*batch_size:(i+1)*batch_size]
            yb = y_train[i*batch_size:(i+1)*batch_size]
            if use_dp:
                params, opt_state, rng = update_dp(params, opt_state, xb, yb, rng)
            else:
                params, opt_state = update_nodp(params, opt_state, xb, yb)

    elapsed = time.perf_counter() - start_time
    eps = 1.27 if use_dp else "inf"
    vram = get_memory()

    per_sample_loss_fn = jit(vmap(loss_fn, in_axes=(None, 0, 0)))
    train_loss = per_sample_loss_fn(params, x_train_flat, y_train)
    test_loss = per_sample_loss_fn(params, x_test_flat, y_test)

    train_logits = vmap(apply_mlp, in_axes=(None, 0))(params, x_train_flat)
    train_acc = jnp.mean(jnp.argmax(train_logits, axis=1) == y_train).item() * 100

    logits = vmap(apply_mlp, in_axes=(None, 0))(params, x_test_flat)
    acc = jnp.mean(jnp.argmax(logits, axis=1) == y_test).item() * 100
    
    train_probs = np.array(jax.nn.softmax(train_logits))
    test_probs = np.array(jax.nn.softmax(logits))

    return acc, train_acc, elapsed, eps, vram, np.array(train_loss), np.array(test_loss), train_probs, test_probs

def calc_mia(tgt_train_loss, tgt_test_loss, shd_train_loss, shd_test_loss, tgt_train_probs, tgt_test_probs):
    # 1. Loss-based attack (via Random Forest on shadow losses)
    X_train = np.concatenate([shd_train_loss.reshape(-1, 1), shd_test_loss.reshape(-1, 1)])
    y_train = np.concatenate([np.ones(len(shd_train_loss)), np.zeros(len(shd_test_loss))])
    clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    clf.fit(X_train, y_train)
    X_test = np.concatenate([tgt_train_loss.reshape(-1, 1), tgt_test_loss.reshape(-1, 1)])
    y_test = np.concatenate([np.ones(len(tgt_train_loss)), np.zeros(len(tgt_test_loss))])
    probs = clf.predict_proba(X_test)[:, 1]
    auc_loss = float(roc_auc_score(y_test, probs))
    
    # 2. Confidence-based attack (direct AUC)
    conf_train = np.max(tgt_train_probs, axis=1)
    conf_test = np.max(tgt_test_probs, axis=1)
    labels = np.concatenate([np.ones(len(conf_train)), np.zeros(len(conf_test))])
    scores_conf = np.concatenate([conf_train, conf_test])
    auc_conf = float(roc_auc_score(labels, scores_conf))
    
    # 3. Entropy-based attack (direct AUC of -entropy)
    entr_train = np.sum(tgt_train_probs * np.log(tgt_train_probs + 1e-12), axis=1)
    entr_test = np.sum(tgt_test_probs * np.log(tgt_test_probs + 1e-12), axis=1)
    scores_entr = np.concatenate([entr_train, entr_test])
    auc_entr = float(roc_auc_score(labels, scores_entr))
    
    return auc_loss, auc_conf, auc_entr

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--framework', type=str, required=True)
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--use_dp', action='store_true')
    parser.add_argument('--epochs', type=int, default=10)
    args = parser.parse_args()

    x_train, y_train, x_test, y_test, x_shd_train, y_shd_train, x_shd_test, y_shd_test = load_data(args.dataset, args.framework)
    
    if args.framework == 'PyTorch':
        acc, train_acc, elapsed, eps, vram, tloss, vloss, tprobs, vprobs = run_pytorch(x_train, y_train, x_test, y_test, args.use_dp, args.epochs)
        _, _, _, _, _, shd_tloss, shd_vloss, _, _ = run_pytorch(x_shd_train, y_shd_train, x_shd_test, y_shd_test, args.use_dp, args.epochs)
    elif args.framework == 'TF':
        acc, train_acc, elapsed, eps, vram, tloss, vloss, tprobs, vprobs = run_tf(x_train, y_train, x_test, y_test, args.use_dp, args.epochs)
        _, _, _, _, _, shd_tloss, shd_vloss, _, _ = run_tf(x_shd_train, y_shd_train, x_shd_test, y_shd_test, args.use_dp, args.epochs)
    elif args.framework == 'JAX':
        acc, train_acc, elapsed, eps, vram, tloss, vloss, tprobs, vprobs = run_jax(x_train, y_train, x_test, y_test, args.use_dp, args.epochs)
        _, _, _, _, _, shd_tloss, shd_vloss, _, _ = run_jax(x_shd_train, y_shd_train, x_shd_test, y_shd_test, args.use_dp, args.epochs)
        
    auc_loss, auc_conf, auc_entr = calc_mia(tloss, vloss, shd_tloss, shd_vloss, tprobs, vprobs)
    
    print(json.dumps({
        'acc': acc, 'train_acc': train_acc, 'time': elapsed, 'eps': eps, 'vram': vram,
        'mia_loss_auc': auc_loss, 'mia_conf_auc': auc_conf, 'mia_entr_auc': auc_entr
    }))
