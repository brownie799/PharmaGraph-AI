"""
A transparent REINFORCE training template.

A true JT-VAE policy-gradient loop must expose differentiable log probabilities
for sampled latent/tree decisions. This module defines the reward and the
required policy interface; it intentionally does not fake gradients through
RDKit or a black-box generator.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import QED, Descriptors

def reward(smiles, predicted_activity=None, toxicity_probability=None):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: return -1.0
    mw=Descriptors.MolWt(mol); logp=Descriptors.MolLogP(mol)
    hbd=Descriptors.NumHDonors(mol); hba=Descriptors.NumHAcceptors(mol)
    violations=sum([mw>=500,logp>=5,hbd>=5,hba>=10])
    qed=QED.qed(mol)
    activity=0.0 if predicted_activity is None else float(predicted_activity)
    tox=0.0 if toxicity_probability is None else float(toxicity_probability)
    # Normalise/transform property predictions for the actual assay before use.
    return float(qed - 0.25*violations + 0.25*np.tanh(activity) - 0.5*tox)

def reinforce_step(policy, optimizer, batch_size=32):
    """
    Required policy API:
      policy.sample(batch_size) -> (actions_or_smiles, log_prob_tensor)
    Replace with the selected JT-VAE policy's differentiable sampling API.
    """
    samples, log_prob = policy.sample(batch_size)
    rewards = np.asarray([reward(s) for s in samples], dtype=np.float32)
    r = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    loss = -(log_prob * log_prob.new_tensor(r)).mean()
    optimizer.zero_grad(); loss.backward(); optimizer.step()
    return float(loss.detach()), float(rewards.mean())
