
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==========================================
# 1. TIME EMBEDDING
# ==========================================

class TimeEmbedding(nn.Module):

    def __init__(self, dim=128):
        super().__init__()

        self.dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )

    def forward(self, t):

        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                half_dim,
                device=t.device
            ).float()
            / (half_dim - 1)
        )

        embeddings = t.float()[:, None] * frequencies[None, :]

        embeddings = torch.cat(
            [
                torch.sin(embeddings),
                torch.cos(embeddings)
            ],
            dim=1
        )

        return self.mlp(embeddings)


# ==========================================
# 2. JSON LAYOUT ENCODER
# ==========================================

class LayoutEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.room_encoder = nn.Sequential(
            nn.Linear(4, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU()
        )

        self.output_layer = nn.Linear(64, 32)

    def forward(self, layouts, room_mask):

        room_features = self.room_encoder(layouts)

        mask = room_mask.unsqueeze(-1)

        global_features = (
            (room_features * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1)
        )

        return self.output_layer(global_features)


# ==========================================
# 3. IMAGE DIFFUSION MODEL
# ==========================================

class ConditionalImageModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.time_embedding = TimeEmbedding(128)

        self.layout_encoder = LayoutEncoder()

        self.time_projection = nn.Linear(128, 32)

        self.input_conv = nn.Conv2d(
            35, 64, kernel_size=3, padding=1
        )

        self.down1 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.GroupNorm(8, 128),
            nn.SiLU()
        )

        self.down2 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.GroupNorm(8, 256),
            nn.SiLU()
        )

        self.middle = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.GroupNorm(8, 256),
            nn.SiLU()
        )

        self.up1 = nn.Sequential(
            nn.Conv2d(256 + 128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU()
        )

        self.up2 = nn.Sequential(
            nn.Conv2d(128 + 64, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU()
        )

        self.output_conv = nn.Conv2d(
            64, 3, kernel_size=3, padding=1
        )

    def forward(self, noisy_images, layouts, t, room_mask):

        layout_features = self.layout_encoder(
            layouts,
            room_mask
        )

        time_features = self.time_embedding(t)

        time_features = self.time_projection(time_features)

        condition = layout_features + time_features

        condition = condition[:, :, None, None].expand(
            -1,
            -1,
            noisy_images.shape[2],
            noisy_images.shape[3]
        )

        x = torch.cat(
            [noisy_images, condition],
            dim=1
        )

        # Encoder
        x1 = self.input_conv(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)

        # Middle
        x3 = self.middle(x3)

        # Decoder
        x = F.interpolate(
            x3,
            size=x2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = self.up1(torch.cat([x, x2], dim=1))

        x = F.interpolate(
            x,
            size=x1.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = self.up2(torch.cat([x, x1], dim=1))

        predicted_noise = self.output_conv(x)

        return predicted_noise


# ==========================================
# 4. CONDITIONAL DIFFUSION
# ==========================================

class ConditionalDiffusion(nn.Module):

    def __init__(self, timesteps=1000):
        super().__init__()

        self.timesteps = timesteps

        self.model = ConditionalImageModel()

        # Noise schedule
        betas = torch.linspace(
            0.0001,
            0.02,
            timesteps
        )

        alphas = 1.0 - betas

        alpha_bars = torch.cumprod(
            alphas,
            dim=0
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    # --------------------------------------
    # Add noise to image
    # --------------------------------------

    def add_noise(self, images, noise, t):

        alpha_bar = self.alpha_bars[t]

        alpha_bar = alpha_bar.reshape(-1, 1, 1, 1)

        noisy_images = (
            torch.sqrt(alpha_bar) * images
            + torch.sqrt(1 - alpha_bar) * noise
        )

        return noisy_images

    # --------------------------------------
    # Training loss
    # --------------------------------------

    def training_loss(self, images, layouts, room_mask):

        batch_size = images.shape[0]

        t = torch.randint(
            0,
            self.timesteps,
            (batch_size,),
            device=images.device
        )

        noise = torch.randn_like(images)

        noisy_images = self.add_noise(
            images,
            noise,
            t
        )

        predicted_noise = self.model(
            noisy_images,
            layouts,
            t,
            room_mask
        )

        loss = F.mse_loss(
            predicted_noise,
            noise
        )

        return loss

    # --------------------------------------
    # Original reverse diffusion
    # --------------------------------------

    @torch.no_grad()
    def sample(self, layouts, room_mask, image_size=224):

        device = layouts.device

        batch_size = layouts.shape[0]

        images = torch.randn(
            batch_size,
            3,
            image_size,
            image_size,
            device=device
        )

        for t in reversed(range(self.timesteps)):

            timestep = torch.full(
                (batch_size,),
                t,
                device=device,
                dtype=torch.long
            )

            predicted_noise = self.model(
                images,
                layouts,
                timestep,
                room_mask
            )

            alpha = self.alphas[t]
            alpha_bar = self.alpha_bars[t]
            beta = self.betas[t]

            images = (
                1 / torch.sqrt(alpha)
            ) * (
                images
                - (beta / torch.sqrt(1 - alpha_bar))
                * predicted_noise
            )

            if t > 0:

                noise = torch.randn_like(images)

                images = images + torch.sqrt(beta) * noise

        images = (images.clamp(-1, 1) + 1) / 2

        return images

    # --------------------------------------
    # Faster generation using DDIM
    # --------------------------------------

    @torch.no_grad()
    def sample_ddim(
        self,
        layouts,
        room_mask,
        image_size=224,
        steps=50
    ):

        if steps < 1 or steps > self.timesteps:
            raise ValueError(
                "Steps must be between 1 and the training timesteps."
            )

        device = layouts.device

        batch_size = layouts.shape[0]

        # Start with random noise
        images = torch.randn(
            batch_size,
            3,
            image_size,
            image_size,
            device=device
        )

        # Select timesteps from original noise schedule
        selected_timesteps = torch.linspace(
            0,
            self.timesteps - 1,
            steps,
            device=device
        ).long()

        # Reverse diffusion using selected steps
        for i in reversed(range(len(selected_timesteps))):

            t = selected_timesteps[i]

            timestep = torch.full(
                (batch_size,),
                t.item(),
                device=device,
                dtype=torch.long
            )

            # Predict noise
            predicted_noise = self.model(
                images,
                layouts,
                timestep,
                room_mask
            )

            alpha_bar = self.alpha_bars[t]

            # Previous selected timestep
            if i > 0:

                previous_t = selected_timesteps[i - 1]

                previous_alpha_bar = self.alpha_bars[previous_t]

            else:

                previous_alpha_bar = torch.tensor(
                    1.0,
                    device=device
                )

            # Estimate original image
            predicted_original = (
                images
                - torch.sqrt(1 - alpha_bar) * predicted_noise
            ) / torch.sqrt(alpha_bar)

            # Calculate previous image
            images = (
                torch.sqrt(previous_alpha_bar) * predicted_original
                + torch.sqrt(1 - previous_alpha_bar) * predicted_noise
            )

        # Convert [-1, 1] to [0, 1]
        images = (images.clamp(-1, 1) + 1) / 2

        return images
