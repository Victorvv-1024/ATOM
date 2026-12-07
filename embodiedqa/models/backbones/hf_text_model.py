from mmengine.model import BaseModule
from transformers import AutoConfig, AutoModel, AutoTokenizer

from embodiedqa.registry import MODELS


@MODELS.register_module()
class TextModelWrapper(BaseModule):
    def __init__(self, name="roberta-base", frozen=True,learnable_parameter_keys=[]):
        """
        Initialize a TextModelWrapper.

        Args:
            name (str): The name of the transformer model to use.
            frozen (bool): Whether to freeze the text model parameters.
            learnable_parameter_keys (list[str]): The keys of the parameters
                that are set to be learnable.
        """
        super().__init__()
        self.config = AutoConfig.from_pretrained(name)
        self.text_model = AutoModel.from_pretrained(name, config=self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.frozen = frozen
        if frozen:
            for name, param in self.text_model.named_parameters():
                if not any(k in name for k in learnable_parameter_keys):
                    param.requires_grad = False

    def forward(self, *args, **kwargs):
        return self.text_model(*args, **kwargs)

    def get_tokenizer(self):
        return self.tokenizer
