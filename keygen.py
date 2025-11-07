# generate_keys.py
import pickle
from phe import paillier
import os

# Crea una directory per salvare le chiavi, se non esiste già
os.makedirs('keys', exist_ok=True)

print("Generazione della coppia di chiavi Paillier in corso...")

# Per un buon bilanciamento tra sicurezza e performance, usiamo 1024 bit.
# Per sistemi in produzione, si potrebbero considerare 2048 o 3072 bit.
pubkey, privkey = paillier.generate_paillier_keypair(n_length=128)

print("Salvataggio delle chiavi nei file 'pubkey.pkl' e 'privkey.pkl'...")
with open('keys/pubkey.pkl', 'wb') as f:
    pickle.dump(pubkey, f)
with open('keys/privkey.pkl', 'wb') as f:
    pickle.dump(privkey, f)

print("\nChiavi generate e salvate con successo nella directory 'keys/'.")