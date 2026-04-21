"""  
Transformer pour la prédiction de structure protéique

Ce module contient toute l'architecture du modèle :
- Features biochimiques des acides aminés
- Encodage positionnel sinusoïdal
- Attention multi-têtes
- Couches d'encodeur Transformer
- Embedding enrichi des protéines
- Modèle complet ProteinTransformer

Architecture basée sur "Attention is All You Need" (Vaswani et al., 2017).
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model

try:
    from ..utils.constants import (
        EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM, DROPOUT_RATE,
        PRED_DENSE_1, PRED_DENSE_2, PRED_DENSE_3, PRED_DROPOUT,
    )
except ImportError:
    from utils.constants import (
        EMBEDDING_DIM, NUM_HEADS, NUM_LAYERS, FF_DIM, DROPOUT_RATE,
        PRED_DENSE_1, PRED_DENSE_2, PRED_DENSE_3, PRED_DROPOUT,
    )


# ============================================================================
# FEATURES BIOCHIMIQUES DES ACIDES AMINÉS
# ============================================================================

# Features biochimiques normalisées [-1, 1]
# Propriétés : Hydrophobicité, Charge pH 7, Volume, pKa, Aromaticité
AA_FEATURES = {
    'A': [1.8, 0.0, 88.6, 0.0, 0.0],   'C': [2.5, 0.0, 108.5, 8.3, 0.0],
    'D': [-3.5, -1.0, 111.1, 3.9, 0.0], 'E': [-3.5, -1.0, 138.4, 4.3, 0.0],
    'F': [2.8, 0.0, 189.9, 0.0, 1.0],  'G': [-0.4, 0.0, 60.1, 0.0, 0.0],
    'H': [-3.2, 0.5, 153.2, 6.0, 1.0], 'I': [4.5, 0.0, 166.7, 0.0, 0.0],
    'K': [-3.9, 1.0, 168.6, 10.5, 0.0],'L': [3.8, 0.0, 166.7, 0.0, 0.0],
    'M': [1.9, 0.0, 162.9, 0.0, 0.0],  'N': [-3.5, 0.0, 114.1, 0.0, 0.0],
    'P': [-1.6, 0.0, 112.7, 0.0, 0.0], 'Q': [-3.5, 0.0, 143.8, 0.0, 0.0],
    'R': [-4.5, 1.0, 173.4, 12.5, 0.0],'S': [-0.8, 0.0, 89.0, 0.0, 0.0],
    'T': [-0.7, 0.0, 116.1, 0.0, 0.0], 'V': [4.2, 0.0, 140.0, 0.0, 0.0],
    'W': [-0.9, 0.0, 227.8, 0.0, 1.0], 'Y': [-1.3, 0.0, 193.6, 10.1, 1.0],
    'X': [0.0, 0.0, 0.0, 0.0, 0.0],
}

def _normalize_features():
    """Normalise les features entre -1 et 1"""
    features = np.array(list(AA_FEATURES.values()))
    for i in range(features.shape[1]):
        col = features[:, i]
        min_val, max_val = col.min(), col.max()
        if max_val > min_val:
            features[:, i] = 2 * (col - min_val) / (max_val - min_val) - 1
    for idx, aa in enumerate(AA_FEATURES.keys()):
        AA_FEATURES[aa] = features[idx].tolist()

_normalize_features()

# Mapping indice → features (compatible avec encodage AA_TO_INT)
INT_TO_FEATURES = {
    0: [0.0] * 5,  # Padding
    1: AA_FEATURES['A'], 2: AA_FEATURES['C'], 3: AA_FEATURES['D'],
    4: AA_FEATURES['E'], 5: AA_FEATURES['F'], 6: AA_FEATURES['G'],
    7: AA_FEATURES['H'], 8: AA_FEATURES['I'], 9: AA_FEATURES['K'],
    10: AA_FEATURES['L'], 11: AA_FEATURES['M'], 12: AA_FEATURES['N'],
    13: AA_FEATURES['P'], 14: AA_FEATURES['Q'], 15: AA_FEATURES['R'],
    16: AA_FEATURES['S'], 17: AA_FEATURES['T'], 18: AA_FEATURES['V'],
    19: AA_FEATURES['W'], 20: AA_FEATURES['Y'], 21: AA_FEATURES['X'],
}


# ============================================================================
# COMPOSANTS DU TRANSFORMER
# ============================================================================


class PositionalEncoding(layers.Layer):
    """Encodage positionnel sinusoïdal (Vaswani et al., 2017)
    
    Ajoute des informations de position à chaque token dans la séquence
    en utilisant des fonctions sinusoïdales de différentes fréquences.
    """
    
    def __init__(self, seq_len, embedding_dim, **kwargs):
        super().__init__(**kwargs)
        self.seq_len = seq_len
        self.embedding_dim = embedding_dim
        
        # Générer l'encodage positionnel
        position = np.arange(seq_len)[:, np.newaxis]
        div_term = np.exp(np.arange(0, embedding_dim, 2) * -(np.log(10000.0) / embedding_dim))
        
        pos_encoding = np.zeros((seq_len, embedding_dim))
        pos_encoding[:, 0::2] = np.sin(position * div_term)
        pos_encoding[:, 1::2] = np.cos(position * div_term)
        
        # Stocker comme poids non-trainable
        self.pos_encoding = self.add_weight(
            name="positional_encoding",
            shape=(1, seq_len, embedding_dim),
            initializer=keras.initializers.Constant(pos_encoding[np.newaxis, :, :]),
            trainable=False
        )
    
    def supports_masking(self):
        """Cette couche supporte le masking et le propage"""
        return True
    
    def call(self, x):
        """Ajoute l'encodage positionnel aux embeddings"""
        return x + self.pos_encoding
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "seq_len": self.seq_len,
            "embedding_dim": self.embedding_dim,
        })
        return config


class MultiHeadAttention(layers.Layer):
    """
    Couche d'attention multi-têtes
    
    L'attention multi-têtes permet au modèle d'apprendre différentes  représentations de l'attention en parallèle, capturant différents types de relations entre les positions.
    
    Params:
    embedding_dim : int
        Dimension de l'embedding.    
    num_heads : int
    depth : int
    wq : layers.Dense
        projection pour les queries
    wk : layers.Dense
        projection pour les keys
    wv : layers.Dense
        projection pour les values
    dense : layers.Dense
        projection de sortie
   
    """
    
    def __init__(self, embedding_dim: int = EMBEDDING_DIM, 
                 num_heads: int = NUM_HEADS, **kwargs):
        """
        Initialise la couche d'attention multi-têtes
        
        """
        super().__init__(**kwargs)
        
        if embedding_dim % num_heads != 0:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) doit être divisible "
                f"par num_heads ({num_heads})"
            )
        
        self.num_heads = num_heads
        self.embedding_dim = embedding_dim
        self.depth = embedding_dim // num_heads
        
        # Projections linéaires pour Q, K, V
        self.wq = layers.Dense(embedding_dim, name="query_projection")
        self.wk = layers.Dense(embedding_dim, name="key_projection")
        self.wv = layers.Dense(embedding_dim, name="value_projection")
        
        # Projection de sortie
        self.dense = layers.Dense(embedding_dim, name="output_projection")
    
    def supports_masking(self):
        """Indique que cette couche supporte le masking"""
        return True
    
    def split_heads(self, x: tf.Tensor, batch_size: int) -> tf.Tensor:
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.depth))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def scaled_dot_product_attention(
        self, 
        q: tf.Tensor, 
        k: tf.Tensor, 
        v: tf.Tensor,
        mask: tf.Tensor = None
    ) -> tuple:
       
        #Calcul des scores d'attention
        matmul_qk = tf.matmul(q, k, transpose_b=True)
        
        #Normalisation
        dk = tf.cast(tf.shape(k)[-1], tf.float32)
        scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)
        
        # Application du masque si fourni
        if mask is not None:
            # Convertir le mask booléen en mask d'attention
            # True (valide) → 0.0, False (padding) → -1e9
            mask_float = tf.cast(tf.logical_not(mask), tf.float32) * -1e9
            # Broadcast le mask de (batch, seq_len) à (batch, 1, 1, seq_len)
            mask_float = mask_float[:, tf.newaxis, tf.newaxis, :]
            scaled_attention_logits += mask_float
        
        # Softmax pour obtenir les poids d'attention
        attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)
        
        # Application des poids aux values
        output = tf.matmul(attention_weights, v)
        
        return output, attention_weights
    
    def call(
        self, 
        query: tf.Tensor, 
        key: tf.Tensor, 
        value: tf.Tensor,
        mask: tf.Tensor = None
    ) -> tf.Tensor:
        
        batch_size = tf.shape(query)[0]
        
        # Projections linéaires
        q = self.wq(query)
        k = self.wk(key)
        v = self.wv(value)
        
        # Division en têtes
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        
        # Attention
        scaled_attention, _ = self.scaled_dot_product_attention(q, k, v, mask)
        
        # Reconstitution
        scaled_attention = tf.transpose(scaled_attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(
            scaled_attention, 
            (batch_size, -1, self.embedding_dim)
        )
        
        # Projection de sortie
        output = self.dense(concat_attention)
        
        return output
    
    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "embedding_dim": self.embedding_dim,
            "num_heads": self.num_heads,
        })
        return config


class TransformerEncoderLayer(layers.Layer):
    """
    Une couche de l'encodeur transformer.
    
    Chaque couche contient :
    - Une couche d'attention multi-têtes (self-attention)
     - Un réseau feed-forward
    - Des connexions résiduelles et normalisation
    
    """
    
    def __init__(
        self,
        embedding_dim: int = EMBEDDING_DIM,
        num_heads: int = NUM_HEADS,
        ff_dim: int = FF_DIM,
        dropout_rate: float = DROPOUT_RATE,
        **kwargs
    ):
        """
        Initialise une couche de l'encodeur.
        
        """
        super().__init__(**kwargs)
        
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        #Attention multi-têtes
        self.mha = MultiHeadAttention(embedding_dim, num_heads)
        
        #réseau feed-forward avec activation Relu
        self.ffn = keras.Sequential([
            layers.Dense(ff_dim, activation="relu", name="ff_dense_1"),
            layers.Dense(embedding_dim, name="ff_dense_2")
        ], name="feed_forward")
        
        # Normalisation
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        # Dropout
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
    
    def supports_masking(self):
        """Indique que cette couche supporte le masking"""
        return True
    
    def call(
        self, 
        x: tf.Tensor, 
        training: bool = False, 
        mask: tf.Tensor = None
    ) -> tf.Tensor:
        # Self-attention avec connexion résiduelle
        attn_output = self.mha(x, x, x, mask)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(x + attn_output)
        
        # Feed-forward avec connexion résiduelle
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        out2 = self.layernorm2(out1 + ffn_output)
        
        return out2
    
    def get_config(self) -> dict:
        config = super().get_config()
        config.update({
            "embedding_dim": self.embedding_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate,
        })
        return config


class TransformerEncoder(layers.Layer):
    """
    Encodeur 
    
    Empile plusieurs couches TransformerEncoderLayer pour créer
    un encodeur profond capable de capturer des représentations
    complexes des séquences
    """
    
    def __init__(
        self,
        num_layers: int = NUM_LAYERS,
        embedding_dim: int = EMBEDDING_DIM,
        num_heads: int = NUM_HEADS,
        ff_dim: int = FF_DIM,
        dropout_rate: float = DROPOUT_RATE,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        if num_layers > 16:
            import warnings
            warnings.warn(
                f"num_layers={num_layers} dépasse 16"
            )
        
        self.num_layers = num_layers
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        # Création des couches
        self.encoder_layers = [
            TransformerEncoderLayer(
                embedding_dim=embedding_dim,
                num_heads=num_heads,
                ff_dim=ff_dim,
                dropout_rate=dropout_rate,
                name=f"encoder_layer_{i}"
            )
            for i in range(num_layers)
        ]
    
    def supports_masking(self):
        """Indique que cette couche supporte le masking"""
        return True
    
    def call(
        self, 
        x: tf.Tensor, 
        training: bool = False, 
        mask: tf.Tensor = None
    ) -> tf.Tensor:
        for layer in self.encoder_layers:
            x = layer(x, training=training, mask=mask)
        
        return x
    
    def get_config(self) -> dict:
        """Retourne la configuration de la couche"""
        config = super().get_config()
        config.update({
            "num_layers": self.num_layers,
            "embedding_dim": self.embedding_dim,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate,
        })
        return config


# ============================================================================
# EMBEDDING ENRICHI DES PROTÉINES
# ============================================================================

class ProteinEmbedding(layers.Layer):
    """Couche d'embedding enrichi pour séquences protéiques
    
    Combine 3 sources d'information par résidu :
    1. Embedding apprenable (identité de l'AA)
    2. Features biochimiques fixes (hydrophobicité, charge, etc.)
    3. Encodage positionnel (position dans la séquence)
    """
    
    def __init__(
        self,
        vocab_size=22,
        embedding_dim=256,
        seq_len=500,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.seq_len = seq_len
        
        # 1. Embedding apprenable (identité AA)
        self.aa_embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embedding_dim,
            embeddings_initializer='glorot_uniform',
            mask_zero=True,
            name="aa_embedding"
        )
        
        # 2. Features biochimiques (fixes, non-apprenables)
        biochem_table = np.array([INT_TO_FEATURES[i] for i in range(22)], dtype=np.float32)
        self.biochem_embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=5,
            embeddings_initializer=keras.initializers.Constant(biochem_table),
            trainable=False,
            mask_zero=False,
            name="biochem_features"
        )
        
        # 3. Fusion des embeddings
        self.concat = layers.Concatenate(name="concat_features")
        self.fusion = layers.Dense(
            embedding_dim,
            activation="gelu",
            name="feature_fusion"
        )
        self.dropout1 = layers.Dropout(0.1)
        
        # 4. Encodage positionnel
        self.pos_encoding = PositionalEncoding(seq_len, embedding_dim)
        
        # 5. Projection finale
        self.projection = layers.Dense(
            embedding_dim,
            activation="gelu",
            name="embedding_projection"
        )
        self.dropout2 = layers.Dropout(0.1)
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6, name="embedding_norm")
    
    def call(self, inputs, training=False):
        """Forward pass
        
        Args:
            inputs: Tensor (batch, seq_len) d'indices AA
            training: Mode entraînement ou inférence
            
        Returns:
            Tensor (batch, seq_len, embedding_dim) enrichi
        """
        # Embeddings
        aa_embed = self.aa_embedding(inputs)  # (batch, seq_len, embedding_dim)
        biochem_feat = self.biochem_embedding(inputs)  # (batch, seq_len, 5)
        
        # Fusion
        x = self.concat([aa_embed, biochem_feat])  # (batch, seq_len, embedding_dim+5)
        x = self.fusion(x)  # (batch, seq_len, embedding_dim)
        x = self.dropout1(x, training=training)
        
        # Encodage positionnel
        x = self.pos_encoding(x)
        
        # Projection finale
        x = self.projection(x)
        x = self.dropout2(x, training=training)
        x = self.layer_norm(x)
        
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "seq_len": self.seq_len,
        })
        return config


# ============================================================================
# MODÈLE COMPLET
# ============================================================================

class ProteinTransformer(Model):
    """Modèle complet pour prédiction de structure protéique
    
    Architecture :
        Séquence → ProteinEmbedding → TransformerEncoder → Prédiction 3D
    """
    
    def __init__(
        self,
        seq_len=500,
        vocab_size=22,
        embedding_dim=256,
        num_layers=6,
        num_heads=16,
        ff_dim=1024,
        dropout_rate=0.1,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate
        
        # 1. Embedding enrichi
        self.protein_embedding = ProteinEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            seq_len=seq_len
        )
        
        # 2. Transformer Encoder
        self.transformer = TransformerEncoder(
            num_layers=num_layers,
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            ff_dim=ff_dim,
            dropout_rate=dropout_rate
        )
        
        # 3. Normalisation post-transformer
        self.layer_norm = layers.LayerNormalization()
        
        # 4. Tête de prédiction (par résidu) - paramètres dans constants.py
        self.pred_dense1 = layers.TimeDistributed(
            layers.Dense(PRED_DENSE_1, activation="gelu", name="pred_dense_1")
        )
        self.pred_dropout1 = layers.TimeDistributed(layers.Dropout(PRED_DROPOUT))
        
        self.pred_dense2 = layers.TimeDistributed(
            layers.Dense(PRED_DENSE_2, activation="gelu", name="pred_dense_2")
        )
        self.pred_dropout2 = layers.TimeDistributed(layers.Dropout(PRED_DROPOUT))
        
        # Couche optionnelle (activée si PRED_DENSE_3 n'est pas None)
        self.pred_dense3 = None
        if PRED_DENSE_3 is not None:
            self.pred_dense3 = layers.TimeDistributed(
                layers.Dense(PRED_DENSE_3, activation="gelu", name="pred_dense_3")
            )
        
        self.pred_output = layers.TimeDistributed(
            layers.Dense(9, activation="linear", name="coords_output")
        )
        
        # 5. Reshape vers (batch, seq_len, 3, 3)
        self.reshape = layers.Reshape((seq_len, 3, 3))
    
    def call(self, inputs, training=False):
        """Forward pass
        
        Args:
            inputs: Tensor (batch, seq_len) d'indices AA
            training: Mode entraînement ou inférence
            
        Returns:
            Tensor (batch, seq_len, 3, 3) coordonnées 3D du backbone
        """
        # Embedding enrichi
        x = self.protein_embedding(inputs, training=training)
        
        # Transformer
        x = self.transformer(x, training=training)
        x = self.layer_norm(x)
        
        # Prédiction par résidu
        x = self.pred_dense1(x)
        x = self.pred_dropout1(x, training=training)
        x = self.pred_dense2(x)
        x = self.pred_dropout2(x, training=training)
        
        # Couche optionnelle (si activée dans constants.py)
        if self.pred_dense3 is not None:
            x = self.pred_dense3(x)
        
        x = self.pred_output(x)
        
        # Reshape vers coordonnées 3D
        x = self.reshape(x)
        
        return x
    
    def get_config(self):
        return {
            "seq_len": self.seq_len,
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate,
        }
