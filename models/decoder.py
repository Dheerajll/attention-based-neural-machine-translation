import torch
import torch.nn as nn
from models.attention import BahdanauAttention

'''
Why do we need this class?
-> We expect 4 hidden states from the encoder
   [4,B,512]
   where first will forward hidden state of layer 1, second will be backeard hidden state 
   of layer 2 and same for layer 2

   but we need to initialization of decoder expects
   [2,B,512]

   So, we need to extract the encoder hidden state from both layers
   and concatenate the forward and backward hidden state resulting 
   [2,B,1024]; layer1 will be [B,1024] so will be layer2


   and again we need to project this into [2,B,512] so we use linear nn layer 
   so we project each layers hidden state [B,1024] -> [B,512]
   then we stack the both projected hidden state resulting [2,B,512]

    We do this because our chosen architecture uses the encoder layer1's hidden state and layer2's hidden
    state to initialize the hidden state of decoders layer1 and layer2.

'''
class DecoderInit(nn.Module):
    def __init__(self, encoder_hidden_size=512, decoder_hidden_size=512):
        super().__init__()

        self.layer1_projection = nn.Linear(
            encoder_hidden_size * 2,
            decoder_hidden_size
        )

        self.layer2_projection = nn.Linear(
            encoder_hidden_size * 2,
            decoder_hidden_size
        )

    def forward(self, encoder_hidden):
        # Encoder layer 1: forward + backward
        layer1 = torch.cat(
            (encoder_hidden[0], encoder_hidden[1]), dim=1
        )

        # Encoder layer 2: forward + backward
        layer2 = torch.cat(
            (encoder_hidden[2], encoder_hidden[3]), dim=1
        )

        # Project into decoder hidden dimensions
        decoder_layer1 = torch.tanh(self.layer1_projection(layer1))
        decoder_layer2 = torch.tanh(self.layer2_projection(layer2))

        # [2, B, 512]
        decoder_hidden = torch.stack(
            (decoder_layer1, decoder_layer2), dim=0
        )



        return decoder_hidden



class Decoder(nn.Module):
    def __init__(self,vocab_size,embedding_dim = 256,padding_idx=3,hidden_size=512,num_layers=2,attention_dim=512,encoder_dim = 1024) -> None:
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=0.2
        )

        self.attention = BahdanauAttention(
            encoder_dim=encoder_dim,
            decoder_dim=hidden_size,
            attention_dim=attention_dim
        )

        '''
        Output projection layer that projects the context vector and current decoder's hidden state
        into logits or vocab size for token prediction.
        '''

        self.output_projection = nn.Linear(
            hidden_size + encoder_dim,
            vocab_size
        )


    def forward(self,inputs,encoder_outputs,source_mask,initial_hidden):

        #Embedding layers

        embedded = self.embedding(inputs)

        #Process entire teacher forced input sequence

        decoder_outputs,hidden = self.gru(embedded,initial_hidden)

        logits_list = []
        attention_list = []


        # Calculate attention separately at every time step

        for t in range(decoder_outputs.size(1)):
            
            #current decoder top layer representation
            decoder_step = decoder_outputs[:,t,:]

            #calculate the attention weights and context vector based on current decode hidden state,

            context,attention_weights = self.attention(decoder_step,encoder_outputs,source_mask)

            # Combine decoder representation and context
            combined = torch.cat(
                (decoder_step, context),
                dim=1
            )

             # Predict vocabulary scores
            logits = self.output_projection(combined)

            logits_list.append(logits)
            attention_list.append(attention_weights)

        # Restore sequence dimension
        logits = torch.stack(logits_list, dim=1)
        attention_weights = torch.stack(attention_list, dim=1)

        return logits, hidden, attention_weights



