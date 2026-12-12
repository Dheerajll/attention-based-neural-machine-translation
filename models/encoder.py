from typing import Any
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence
import torch
import torch.nn as nn

class Encoder(nn.Module):
    def __init__(self,vocab_size,
                 embedding_dim = 256,
                 hidden_size = 512,
                 num_layers = 2,
                 padding_idx = 3 ):
        super().__init__()

        self.embedding = nn.Embedding(
            embedding_dim=embedding_dim,
            num_embeddings=vocab_size,
            padding_idx=padding_idx
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=0.2
        )


    def forward(self,inputs,source_lengths):

        '''Passing the inputs that will be the shape of [B,S]
            B is batch size and S is sequence length
            Shape of embedded will be [B,S,256]
        '''
        #Embedding layer
        embedded =self.embedding(inputs)


        '''
        Now we pack the sequence so GRU can avoid processing the paddings
        '''

        #Pack the sequences
        packed = pack_padded_sequence(
            embedded,
            source_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
    )

        #GRU layer
        '''
        Takes the embedded as the input and returns hidden , the final hidden state of each layer forward and backward
        with shape [4,B,512] and outputs, the intermediate hidden state for each token position in layer 2
        as [B,S,1024]

        the outputs will be packed output
        '''
        packed_outputs,hidden = self.gru(packed)

        #unpacking the packed outputs

        outputs, _ = pad_packed_sequence(
            packed_outputs,
            batch_first=True,
            total_length=inputs.size(1)
        )
        '''
        One note the reason we pack and unpack the padding is because packed_padding has a special datatype
        that the gru can acknowledge and use but the gru then produces the packed_outputs which we have to unpack
        to get our desired output.
        '''
        return outputs,hidden
    