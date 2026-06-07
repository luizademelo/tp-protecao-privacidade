import jax
import jax.numpy as jnp
from jax import grad, vmap, jit, random
import optax

def loss_single(params, x, y, model_apply_fn):
    logits = model_apply_fn(params, x)
    # Sparse categorical cross entropy funcional
    one_hot = jax.nn.one_hot(y, 10)
    loss = -jnp.sum(one_hot * jax.nn.log_softmax(logits))
    return loss

def make_dp_update_step(model_apply_fn, max_grad_norm=1.0, noise_multiplier=1.1, lr=0.01):
    tx = optax.sgd(learning_rate=lr)

    @jit
    def dp_step(params, opt_state, x_batch, y_batch, rng_key):
        # Vetoriza o gradiente individual de cada exemplo no lote
        grad_fn = vmap(grad(loss_single, argnums=0), in_axes=(None, 0, 0, None))
        grads_per_sample = grad_fn(params, x_batch, y_batch, model_apply_fn)

        # Funcao interna para aplicar o clipping individual nas folhas da arvore
        def clip_sample(sample_grads):
            leaves, treedef = jax.tree_util.tree_flatten(sample_grads)
            norm = jnp.sqrt(sum(jnp.sum(l ** 2) for l in leaves))
            scale = jnp.minimum(1.0, max_grad_norm / (norm + 1e-8))
            return jax.tree_util.tree_map(lambda x: x * scale, sample_grads)

        clipped_grads_per_sample = vmap(clip_sample)(grads_per_sample)

        # Media dos gradientes
        summed_grads = jax.tree_util.tree_map(lambda x: jnp.sum(x, axis=0), clipped_grads_per_sample)
        batch_size = x_batch.shape[0]

        # Adicao do ruido gaussiano em cada folha dos gradientes compilados
        keys = random.split(rng_key, len(jax.tree_util.tree_leaves(summed_grads)) + 1)
        noise_key, leaves_keys = keys[0], keys[1:]

        leaves, treedef = jax.tree_util.tree_flatten(summed_grads)
        noisy_leaves = []
        for leaf, k in zip(leaves, leaves_keys):
            std = noise_multiplier * max_grad_norm
            noise_val = random.normal(k, shape=leaf.shape) * std
            noisy_leaves.append((leaf + noise_val) / batch_size)

        final_grads = jax.tree_util.tree_unflatten(treedef, noisy_leaves)

        updates, new_opt_state = tx.update(final_grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)

        return new_params, new_opt_state, noise_key

    return dp_step
