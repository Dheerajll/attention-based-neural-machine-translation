from typing import Any

import torch.nn as nn

from models.decoder import Decoder, DecoderInit
from models.encoder import Encoder

class Seq2Seq(nn.Module):
    def __init__(self,vocab_size,
                 embedding_dim=256,
                 encoder_hidden_size=512,
                 decoder_hidden_size = 512,
                 num_layers = 2,
                 attention_dim = 512,
                 padding_idx = 3
                 ) -> None:
        super().__init__()

        self.encoder = Encoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=encoder_hidden_size,
            num_layers=num_layers,
            padding_idx=padding_idx
        )

        self.decoder = Decoder(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
            hidden_size=decoder_hidden_size,
            num_layers=num_layers,
            attention_dim=attention_dim,
            encoder_dim=encoder_hidden_size*2,

        )

        self.decoder_init = DecoderInit(
            encoder_hidden_size=encoder_hidden_size,
            decoder_hidden_size=decoder_hidden_size
        )

    def forward(self,source,source_lengths,source_mask,decoder_input):

        #encode the source sentence
        encoder_outputs,encoder_hidden = self.encoder(source,source_lengths)

        #calculate the initial decoder hidden states 
        initial_hidden = self.decoder_init(encoder_hidden)

        #calculate the logits, decoders hidden and attention weights

        logits,decoder_hidden,attention_weights = self.decoder(
            inputs=decoder_input,
            encoder_outputs=encoder_outputs,
            source_mask=source_mask,
            initial_hidden=initial_hidden
        )

        return logits,attention_weights