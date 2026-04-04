import importlib
import torch
import torch.nn as nn


class ModelManager(nn.Module):
    _MODEL_REGISTRY = {
        "GcVit": ("NN.GcVit_rod", "GCViT"),
        # "OtroModelo": ("ruta.modulo", "Clase"),
    }

    def __init__(
        self,
        device="cpu",
        dtype=torch.float32,
        nnModel="GcVit",
        input_shape=(1, 1, 128, 128),  # (B,C,N,N)
        output_dim=68,
        wts=None,
    ):
        super().__init__()

        self.device = device
        self.dtype = dtype
        self.nnModel = nnModel
        self.input_shape = tuple(input_shape)
        self.output_dim = int(output_dim)
        self.wts = wts

        if len(self.input_shape) != 4:
            raise ValueError(f"input_shape debe ser (B,C,N,N). Recibido: {self.input_shape}")

        _, C, N1, N2 = self.input_shape
        if N1 != N2:
            raise ValueError(f"Se espera input cuadrado (N==N). Recibido: {self.input_shape}")

        self.in_chans = int(C)
        self.N = int(N1)
        self.num_classes = self.output_dim

        # Mantenemos la lógica original
        if self.in_chans == 1:
            self.nnModel_input_type = "full_frame"
            self.res_nnModel = self.N
            self.channels_nnRes = None
        else:
            self.nnModel_input_type = "channels"
            self.channels_nnRes = self.N
            self.res_nnModel = None

        ModelClass = self._import_model_class(self.nnModel)

        # Construcción (igual idea que tu versión original)
        if self.nnModel_input_type == "full_frame":
            if self.nnModel == "GcVit":
                if self.res_nnModel == 128:
                    self.NN = ModelClass(
                        num_classes=self.num_classes,
                        depths=[2, 2, 6, 2],
                        num_heads=[2, 4, 8, 16],
                        window_size=[4, 4, 8, 4],
                        resolution=self.res_nnModel,
                        in_chans=self.in_chans,
                        dim=64,
                        mlp_ratio=3,
                        drop_path_rate=0.2,
                    )
                elif self.res_nnModel == 256:
                    self.NN = ModelClass(
                        num_classes=self.num_classes,
                        depths=[2, 2, 6, 2],
                        num_heads=[2, 4, 8, 16],
                        window_size=[8, 8, 16, 8],
                        resolution=self.res_nnModel,
                        in_chans=self.in_chans,
                        dim=64,
                        mlp_ratio=3,
                        drop_path_rate=0.2,
                    )
                elif self.res_nnModel == 64:
                    self.NN = ModelClass(
                        num_classes=self.num_classes,
                        depths=[2, 2, 6, 2],
                        num_heads=[2, 4, 8, 16],
                        window_size=[2, 2, 4, 2],
                        resolution=self.res_nnModel,
                        in_chans=self.in_chans,
                        dim=64,
                        mlp_ratio=3,
                        drop_path_rate=0.2,
                    )
                
                else:
                    raise ValueError(f"Resolución no soportada (full_frame): {self.res_nnModel}")

        elif self.nnModel_input_type == "channels":
            if self.nnModel == "GcVit":
                if self.channels_nnRes % 32 != 0:
                    raise ValueError(
                        f"channels_nnRes debe ser múltiplo de 32 para GCViT. Recibido: {self.channels_nnRes}"
                    )
                window = self.channels_nnRes // 32
                self.NN = ModelClass(
                    num_classes=self.num_classes,
                    depths=[2, 2, 6, 2],
                    num_heads=[2, 4, 8, 16],
                    window_size=[window, window, window * 2, window],
                    resolution=self.channels_nnRes,
                    in_chans=self.in_chans,
                    dim=64,
                    mlp_ratio=3,
                    drop_path_rate=0.2,
                )
        else:
            raise ValueError(f"Tipo de input no soportado: {self.nnModel_input_type}")

        # Igual que antes: modelo en float32 y a device
        self.NN = self.NN.to(torch.float32).to(self.device)
        # y luego dtype final si quieres
        if self.dtype is not None:
            self.NN = self.NN.to(self.dtype)

        # Si te pasan wts "puros", los carga
        if self.wts is not None:
            obj = torch.load(self.wts, map_location=self.device)
            if isinstance(obj, dict) and "state_dict" in obj:
                obj = obj["state_dict"]
            self.NN.load_state_dict(obj)

    def _import_model_class(self, name: str):
        if name not in self._MODEL_REGISTRY:
            raise ValueError(f"Modelo no soportado: {name}. Disponibles: {list(self._MODEL_REGISTRY.keys())}")
        module_path, class_name = self._MODEL_REGISTRY[name]
        module = importlib.import_module(module_path)
        return getattr(module, class_name)

    def forward(self, x):
        return self.NN(x)

    # ---------------------------------------------------------------------
    # NUEVO: Guardar/cargar el objeto completo (arquitectura+pesos+specs)
    # ---------------------------------------------------------------------
    def save_full(self, path: str):
        """
        Guarda el ModelManager COMPLETO (incluye NN, input_shape, output_dim, etc).
        """
        torch.save(self, path)

    @staticmethod
    def load_full(path: str, device="cpu", dtype=None):
        """
        Carga el ModelManager COMPLETO sin reconstruir nada.
        - device: dónde quieres dejarlo (independiente del guardado).
        - dtype: si lo pasas, fuerza dtype final (opcional).
        """
        # map_location mueve los tensores al device durante el load
        model = torch.load(path, map_location=device,weights_only = False)

        if not isinstance(model, ModelManager):
            raise TypeError(f"El archivo no contiene un ModelManager. Tipo: {type(model)}")

        # Asegura coherencia de atributos + mueve módulos
        model.device = device
        if dtype is not None:
            model.dtype = dtype

        model = model.to(device)
        if dtype is not None:
            model = model.to(dtype)

        # Por si tu NN se usa directamente
        model.NN = model.NN.to(device)
        if dtype is not None:
            model.NN = model.NN.to(dtype)

        return model
