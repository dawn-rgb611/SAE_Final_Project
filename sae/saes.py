import torch
import torch.nn as nn
import torch.nn.functional as F

class SAE(torch.nn.Module):
    def __init__(
        self,
        dimin=2,
        width=5,
        sae_type="relu",
        kval_topk=None,
        normalize_decoder=False,
        lambda_init=None,
    ):
        """
        dimin: (int)
            input dimension
        width: (int)
            width of the encoder
        sae_type: (str)
            one of 'relu', 'topk'
        kval_topk: (int)
            k in topk sae_type
        normalize_decoder: (bool)
            whether to normalize the decoder weights to unit norm
        """
        super(SAE, self).__init__()
        if sae_type not in {"relu", "topk"}:
            raise ValueError("Invalid sae_type. Supported: 'relu', 'topk'")

        self.sae_type = sae_type
        self.width = width
        self.dimin = dimin
        self.normalize_decoder = normalize_decoder

        ## Encoder parameters
        self.be = nn.Parameter(torch.zeros((1, width)))
        self.Ae = nn.Parameter(torch.randn((width, dimin))) #N(0,1) init

        ## Decoder parameters
        self.bd = nn.Parameter(torch.zeros((1, dimin)))
        self.Ad = nn.Parameter(torch.randn((dimin, width))) #N(0,1) init
        with torch.no_grad():
            self.Ad.copy_(self.Ae.T) #at init, decoder is the transpose of encoder

        # Kept for backward compatibility with existing training code.
        lambda_init = 1 / (4 * dimin) if lambda_init is None else lambda_init
        lambda_pre = softplus_inverse(lambda_init)
        self.lambda_pre = nn.Parameter(lambda_pre, requires_grad=False)
        
        # Topk parameter
        if sae_type == "topk":
            if kval_topk is not None:
                self.kval_topk = kval_topk
            else:
                raise ValueError("kval_topk must be provided for topk sae_type")


    @property
    def lambda_val(self): #lambda_val is lambda, forced to be positive here
        return F.softplus(self.lambda_pre)


    def forward(self, x, return_hidden=False):
        lam = self.lambda_val

        if self.sae_type == "relu":
            x = x-self.bd #pre-encoder bias
            x = torch.matmul(x, self.Ae.T) + self.be
            xint = F.relu(lam*x)
            if self.normalize_decoder:
                eps = 1e-6
                Ad_unit = self.Ad / (eps+torch.linalg.norm(self.Ad, dim=0, keepdim=True))
                x = torch.matmul(xint, Ad_unit.T) + self.bd
            else:
                x = torch.matmul(xint, self.Ad.T) + self.bd

        elif self.sae_type == "topk":
            x = x-self.bd
            x = torch.matmul(x, self.Ae.T)
            _, topk_indices = torch.topk(F.relu(x), self.kval_topk, dim=-1)
            mask = torch.zeros_like(x)
            mask.scatter_(-1, topk_indices, 1)
            xint = x * mask* lam
            if self.normalize_decoder:
                eps = 1e-6
                Ad_unit = self.Ad / (eps + torch.linalg.norm(self.Ad, dim=0, keepdim=True))
                x = torch.matmul(xint, Ad_unit.T) + self.bd
            else:
                x = torch.matmul(xint, self.Ad.T) + self.bd

        else:
            raise ValueError("Invalid sae_type")

        if not return_hidden:
            return x
        else:
            return x, xint



def softplus_inverse(input, beta=1.0, threshold=20.0):
        """"
        inverse of the softplus function in torch
        """
        if isinstance(input, float):
                input = torch.tensor([input])
        if input*beta<threshold:
                return (1/beta)*torch.log(torch.exp(beta*input)-1.0)
        else:
              return input[0]

def step_fn(input, threshold, bandwidth):
    # Backward-compatible helper; no custom gradient needed for relu/topk runs.
    return (input > threshold).type(input.dtype)