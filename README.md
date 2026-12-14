
 <h1 align="center">🛑 Restructuring 🛑</h1>
<div align="center">
  <h1>🏃 Sports Hub</h1>
</div>

<div align="center">
  <img src="./media/collage.png">
</div>

<br/>

<p align="center">
  <a href="https://sports-hub.tech/"><strong>🔗 Check out the website for live demo's here</strong></a>
</p>

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/aqua.png)

 <h1 align="center">🛑 Restructuring 🛑</h1>

- now using custom PPO algorithm
- new agent models

For now train:

```
uv run -m sports_hub.train --env sprint_humanoid
uv run -m sports_hub.train --env sprint_quadruped

uv run -m sports_hub.train --env fetch_humanoid
uv run -m sports_hub.train --env fetch_quadruped

uv run -m sports_hub.train --env longjump_humanoid
uv run -m sports_hub.train --env longjump_quadruped

uv run -m sports_hub.train --env gaps_humanoid
uv run -m sports_hub.train --env hurdles_quadruped
```

And inference:

```
uv run -m sports_hub.play --env sprint_humanoid
uv run -m sports_hub.play --env sprint_quadruped

uv run -m sports_hub.play --env fetch_humanoid
uv run -m sports_hub.play --env fetch_quadruped

uv run -m sports_hub.play --env longjump_humanoid
uv run -m sports_hub.play --env longjump_quadruped

uv run -m sports_hub.play --env gaps_humanoid
uv run -m sports_hub.play --env hurdles_quadruped
```

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/aqua.png)

## 📦 Dependencies

[![MuJoCo Badge](https://custom-icon-badges.demolab.com/badge/MuJoCo-0B2D8C?style=for-the-badge&logo=mujoco2&logoColor=white)](https://mujoco.readthedocs.io/en/stable/overview.html)
[![JAX Badge](https://custom-icon-badges.demolab.com/badge/JAX-black?style=for-the-badge&logo=JAX&logoColor=white)](https://docs.jax.dev/en/latest/quickstart.html)
[![Flax Badge](https://custom-icon-badges.demolab.com/badge/Flax-black?style=for-the-badge&logo=flax&logoColor=white)](https://flax-linen.readthedocs.io/en/latest/)
[![Nvidia Badge](https://img.shields.io/badge/NVIDIA-76B900?logo=nvidia&logoColor=fff&style=for-the-badge)](https://www.nvidia.com/en-gb/geforce/drivers/)

![-----------------------------------------------------](https://raw.githubusercontent.com/andreasbm/readme/master/assets/lines/aqua.png)

## 🙏 Credits

Developed by [**Theo Moore-Calters**](https://www.linkedin.com/in/theo-moore-calters/)

[![GitHub Badge](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/i1Cps)
[![LinkedIn Badge](https://custom-icon-badges.demolab.com/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin_logo_working&logoColor=0000)](https://linkedin.com/in/theo-moore-calters)

#### Special thanks to

[![Luda Badge](https://custom-icon-badges.demolab.com/badge/LUDA-white?style=for-the-badge&logo=luda_logo1&logoColor=000000)](https://ludaprojects.com/) [![MuJoCo Badge](https://custom-icon-badges.demolab.com/badge/MuJoCo-0B2D8C?style=for-the-badge&logo=mujoco2&logoColor=white)](https://mujoco.org/)

## 📜 License

This project is licensed under the MIT License.  
See the [LICENSE](./LICENSE) file for details.
