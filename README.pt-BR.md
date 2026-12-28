# OpenRR

[English](README.md) | Português (Brasil) | [简体中文](README.zh-CN.md)

> **Este projeto acabou.** A última versão é a 0.2.4, lançada em dezembro de 2026. Ela continua funcionando e pode ser baixada,
> mas ninguém a mantém: não haverá correções nem suporte a drivers ou jogos novos, e issues e pull requests podem ficar
> sem resposta.
>
> O código é software livre sob a GPL-3.0-or-later. Forks são bem-vindos: mantenha a licença e os créditos, e use um nome
> seu. Comece pelo [BUILDING.md](BUILDING.md). Veja também os [problemas conhecidos](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/KNOWN-ISSUES.md)
> e os [drivers futuros](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md) (em inglês).

O OpenRR roda a rede do DLSS Ray Reconstruction da NVIDIA (`nvngx_dlssd.dll` 310.9.1, preset F) em placas AMD Radeon
RX 9000 (RDNA4), com kernels escritos do zero. É o runtime de Ray Reconstruction do projeto OpenNR e roda dentro do
[fork OpenNR do OptiScaler](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler): quando um jogo pede DLSS Ray
Reconstruction, o OptiScaler entrega o quadro ao OpenRR. Placas RX 7000 e gráficos integrados RDNA3 / RDNA 3.5 são
experimentais.

**Estado:** 0.2.4, a última versão, dezembro de 2026. O Linux pelo Proton é experimental.

Copyright (c) 2026 Matheus Ferreira de Souza. Licença: GPL-3.0-or-later; a 0.1.7 e as anteriores são MIT (veja
[Licença](#licença)).

Discord: <https://discord.gg/2Tvt9KNWTt> · Ko-fi: <https://ko-fi.com/T6T213OVFE>

## Requisitos

- **Placa**: uma RX 9000 (RDNA4). Placas RX 7000 e gráficos RDNA3 / RDNA 3.5 (Radeon 780M, 890M, 8060S) são
  experimentais, com kernels compilados para RDNA3. Outras placas ainda não são suportadas.
- **Driver**: AMD Adrenalin 26.11.2 ou mais novo. Para drivers mais
  novos que esta versão, veja o [FUTURE-DRIVERS.md](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md) (em inglês). No Linux, o RADV do Mesa: veja
  [OpenNR no Linux](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/docs/LINUX.pt-BR.md).
- **Jogo**: um jogo D3D12 ou Vulkan que use DLSS Ray Reconstruction.
- **Arquivo da NVIDIA**: `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 ou 310.9.16. O OpenRR monta os pesos a partir
  desse arquivo quando o jogo abre.
  Se o jogo traz outra versão, o Ray Reconstruction fica no FSR-RR. Este projeto não distribui nenhum arquivo da
  NVIDIA.

## Instalação e uso

Use o [OpenNR Installer](https://github.com/zmodelerlover/OpenNR-Installer/releases). Na rota do OptiScaler, o OpenRR
vem marcado por padrão nas RX 9000. O instalador coloca o `OpenNrRrRuntime.dll` e a pasta `opennr-rr\shaders\` ao lado
do OptiScaler e acrescenta a DLL 310.9.1 quando o jogo não a tem. Nas RX 7000 e nos gráficos RDNA3 / RDNA 3.5 ele é
experimental e fica desmarcado, a não ser que você marque; essas placas recebem também `opennr-rr\shaders-gfx11\`.

No jogo, as opções do OpenRR ficam na seção `[OpenNR-RR]` do OptiScaler e na lista de upscalers do menu do Insert.

Três modos, escolhidos no menu ou com `Mode` em `[OpenNR-RR]` (`new`, `fast`, `legacy`), que trocam na hora:

- **New** (padrão): kernels mais baratos.
- **Fast (experimental)**: o New com mais cortes, e os níveis mais fundos da rede lidos do quadro anterior.
- **Legacy**: os kernels mais próximos dos da NVIDIA.

**FP8 (experimental)**, desligado por padrão: uma caixa de seleção abaixo do modo no menu, ou `Fp8` em `[OpenNR-RR]`. Roda parte
das redes New e Fast em FP8 na RX 9000 (cerca de 1-2% menos tempo de GPU) e troca na hora; na primeira vez compila os
kernels em segundo plano. Pontos muito claros (faíscas, luzes pequenas) podem ficar um pouco diferentes. O Legacy
ignora a opção, e as RX 7000 não a têm.

**SSS guide values** (no menu, ou `ClampSssGuide` em `[OpenNR-RR]`), desligado por padrão: "Clamp negatives" deixa o ruído
no vidro do Resident Evil Requiem menos visível de perto. É um contorno: o jogo manda esses valores de propósito.

## Plugin para o OptiScaler oficial (`openrr-amd.asi`)

O OpenRR também vem como plugin ASI para o OptiScaler oficial, escrito pelo TheAutomatic (o fork OpenRR-ASI dele) e
incorporado aqui. O plugin leva o runtime dentro dele, então não precisa do `OpenNrRrRuntime.dll`.

- Coloque `openrr-amd.asi` na pasta `plugins` do OptiScaler, e o `openrr-amd.ini` e a pasta `openrr-amd` (kernels e
  textos do menu) ao lado do OptiScaler. Ponha `LoadAsiPlugins=true` no `OptiScaler.ini`. O jogo precisa do
  `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 ou 310.9.16. As placas são as mesmas da rota do fork.
- OptiScaler 0.10 (as versões nightly com a API de plugins): o OpenRR se registra como provedor de Ray Reconstruction e
  ganha uma aba OpenRR em PLUGINS no menu do OptiScaler (estado, opções, botão Re-init Upscaler). A aba está em inglês,
  chinês simplificado, japonês e coreano (`Language`).
- OptiScaler 0.9.5 e anteriores, sem a API de plugins: o OpenRR pega o Ray Reconstruction nas entradas NGX do
  OptiScaler, como o plugin fazia antes. Ali não há aba no jogo: as opções ficam no `openrr-amd.ini`.
- No OptiScaler do OpenNR o OpenRR já vem embutido; ali o plugin não faz nada.
- `Compiler` (a caixa `Kernels` na aba): `auto` (padrão) é `aco` no D3D12 e `llpc` no Vulkan. `aco` roda o conjunto
  de kernels do TheAutomatic com registros ACO feitos fora do jogo (`openrr-amd\shaders-aco` e `openrr-amd\aco`) na
  RX 9000; sem as duas pastas, e na RX 7000, volta para o `llpc` e a aba diz por quê. `llpc` roda os kernels do OpenRR
  0.1.7, compilados pelo driver. O Legacy roda esses kernels LLPC com qualquer escolha: a mesma imagem do Legacy do
  ACO, com uns 7% menos de tempo de GPU. Os registros são feitos no Linux com o Mesa (`asi\build\mesa`).
- Roda junto com o `dlssnr-amd.asi` do mochizuki.

## Desempenho e qualidade

| Modo | Performance 1080p | Quality 1080p | Contra a saída da NVIDIA (placa RTX) |
|---|---|---|---|
| New | cerca de 2,0 ms | cerca de 2,9 ms | cerca de 60,8 dB na imagem exibida |
| Fast (experimental) | cerca de 1,8 ms | cerca de 2,75 ms | cerca de 55 dB na imagem exibida |
| Legacy | cerca de 2,2 ms | cerca de 3,27 ms | cerca de 63 dB na imagem exibida |

Medido numa RX 9070 XT, fora de jogo. Na primeira vez que abre, os kernels do New e do Fast são compilados em segundo
plano, e a imagem fica no Legacy até eles ficarem prontos. O Fast varia mais de um quadro para o outro em movimento e
em pontos muito claros: confira isso antes de adotar o modo.

Testado no Cyberpunk 2077, Resident Evil Requiem, Hogwarts Legacy e Neverness to Everness (D3D12), e no Indiana Jones
and the Great Circle (Vulkan).

## Como funciona

- **Jogos D3D12**: os kernels rodam no próprio dispositivo do jogo e são gravados na command list do jogo.
- **Jogos Vulkan**: os kernels rodam no `VkDevice` do jogo e são gravados no command buffer dele.
- A rede é montada numa thread em segundo plano quando o jogo abre. Até ela ficar pronta, os quadros passam apenas
  escalados.
- **NR**: em jogos D3D12, o DLSS 5 NR do mochizuki pode rodar sobre a imagem sem ruído; a mudança que ele faz fica num
  histórico próprio e é somada à imagem exibida, e assim o histórico da rede continua limpo.

### Sala limpa

- Os kernels, o carregador de pesos e o runtime são trabalho nosso. Nenhum port GPL do Ray Reconstruction foi aberto ou
  usado, e nenhum código do OptiScaler foi copiado para cá.
- O que a rede faz foi descoberto a partir de capturas do runtime da NVIDIA em hardware da NVIDIA, e cada etapa é
  conferida contra essas capturas.
- Nenhum binário, peso ou kernel extraído da NVIDIA está neste repositório ou nas releases. Os pesos são lidos do
  `nvngx_dlssd.dll` do próprio jogador, no PC dele.

## Como compilar

O [BUILDING.md](BUILDING.md) tem todas as opções, os outros conjuntos de kernels e os testes. O [DEVELOPMENT.md](DEVELOPMENT.md) explica o
código, para quem quiser continuar o projeto. Os dois estão em inglês.

Precisa do Visual Studio 2026 (MSVC), CMake 3.24 ou mais novo, Python 3 e o Vulkan SDK (pelo `glslangValidator` e pelo `dxc`).

```
cmake -S gpu -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --target runtime_stage
```

Depois disso, `build\stage\` tem o que vai no pacote: `OpenNrRrRuntime.dll` e `opennr-rr\shaders\`. A interface C está
em `runtime\include\opennr_rr_api.h`.

Os kernels da RX 7000 saem de um segundo build, cuja pasta `stage\opennr-rr\shaders\` vai no pacote como
`opennr-rr\shaders-gfx11\`:

```
cmake -S gpu -B build-gfx11 -G "Visual Studio 18 2026" -A x64 -DONR_GFX11=ON -DONR_SPLIT_C=128
cmake --build build-gfx11 --config Release --target runtime_stage
```

O plugin e a pasta dele (`build-asi\stage-asi\`); para o conjunto de kernels ACO, um build separado com
`-DONR_ACO_SET=ON`, cuja pasta `stage\opennr-rr\shaders\` vai no pacote como `shaders-aco`. Os kernels padrão da RX 9000
no D3D12 são esse conjunto, então o pacote leva `shaders-aco` e os registros dele, `aco\gfx1200\` e `aco\gfx1201\`, ao
lado de `shaders`:

```
cmake -S gpu -B build-asi -G "Visual Studio 18 2026" -A x64 -DONR_ASI=ON
cmake --build build-asi --config Release --target asi_stage
```

Para o Linux (RADV, RX 9000) o mesmo conjunto é compilado mais uma vez com `-DONR_RADV=ON`, cuja pasta
`stage\opennr-rr\shaders\` vai no pacote como `shaders-radv`: sem registros, o RADV compila o SPIR-V. Sem a pasta, o Linux
usa `shaders`.

| Pasta | O que tem |
|---|---|
| `gpu\` | os kernels (GLSL compute), o motor, o carregador de pesos e um harness de teste |
| `runtime\` | o `OpenNrRrRuntime.dll`, a interface C dele e os validadores D3D12 e Vulkan |
| `asi\` | o plugin `openrr-amd.asi` para o OptiScaler |

## Limites conhecidos

- Só o `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 ou 310.9.16 é aceito; com outra versão o jogo fica no FSR-RR.
- O NR sobre a imagem do OpenRR ainda não roda em jogos Vulkan.
- O FP8 é só para RX 9000.
- Linux: só a RX 9070 XT foi testada.
- O ruído em vidro e reflexos com a câmera em movimento (Resident Evil Requiem) vem do próprio preset F: placas NVIDIA
  também mostram com esse preset.
- DOOM: The Dark Ages não é suportado: o menu dele esconde o DLSS em GPUs AMD.

## Projetos relacionados

- [OpenSR](https://github.com/OpenNeuralRendering/OpenSR): DLSS Super Resolution em AMD.
- [OpenFG](https://github.com/OpenNeuralRendering/OpenFG): DLSS Frame Generation em AMD.
- [Fork OpenNR do OptiScaler](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler) e o
  [OpenNR Installer](https://github.com/zmodelerlover/OpenNR-Installer/releases).

## Créditos

- TheAutomatic: o plugin para o OptiScaler, o ciclo de vida por command list e o conjunto de kernels ACO (do fork
  OpenRR-ASI dele), o trabalho de memória, inicialização e pré-alocação para DRS (pull request #1), e as entradas de
  referência do RR_Contrast usadas para comparar o OpenRR com o runtime da NVIDIA. A 0.2.1 também traz correções do
  [OtterRR](https://github.com/TheAutomatic/OtterRR) dele.
- mochizuki0323 ([DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)): o DLSS 5 NR que roda sobre a imagem do
  OpenRR.

## Licença

Copyright (c) 2026 Matheus Ferreira de Souza.

A partir da versão seguinte à 0.1.7, o OpenRR é software livre sob a GNU General Public License, versão 3 ou (a seu
critério) qualquer versão posterior (GPL-3.0-or-later). O texto completo está em [`LICENSE`](LICENSE). As partes de
terceiros seguem as próprias licenças, listadas em [`THIRD_PARTY.md`](THIRD_PARTY.md).

mochizuki0323 e TheAutomatic também podem usar este código sob a licença MIT: veja [`MIT-PERMISSION.md`](MIT-PERMISSION.md).

O OpenRR da 0.1.0 à 0.1.7 saiu sob a licença MIT e continua sob ela.

NVIDIA, DLSS e o modelo do DLSS são da NVIDIA. Este projeto não tem ligação com a NVIDIA nem com a AMD.
