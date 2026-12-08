# Homework 1: GPU Media Worker

Ten die-cast toy cars, generated with Sana on one Nebius Endpoint, then costed the way lesson 05 splits a run into a fixed part and a per-image part.

The course materials in this repository stay under the [MIT license](LICENSE) copyright Nebius and DataTalks.Club. This page is the homework write-up.

## Idea

A set of ten 1:64 die-cast toy cars that read as one collection: the same studio background, scale, and lighting, with a different body and color each time. The prompts describe the object and leave the brand name out. Lesson 02 asks for prompts without brands, and Sana draws fake logos when a brand is named.

## How it ran

| Choice | What I used |
|---|---|
| Model | `Efficient-Large-Model/Sana_1600M_1024px_diffusers` |
| Modality | Image |
| How | Nebius Serverless AI Endpoint, called from the laptop |
| GPU | One preemptible L40S |
| Price | $0.81 per hour, from the Endpoint form on 8 Dec 2026 |
| Settings | 512×512, 20 steps, guidance 4.5, seeds 7 through 16 |

The runner is [`01-consistent-media-generation-on-serverless-gpus/code/homework1.py`](01-consistent-media-generation-on-serverless-gpus/code/homework1.py). It uses the lesson helpers: `setup_endpoint`, `wait_ready`, `ImageGenerator`, and `calculate_cost` in `common.py`.

Steps:

1. Create the Sana Endpoint from the cookbook template and leave it on a preemptible L40S. Copy the token once, into `code/.env`. That file is gitignored.
2. Note the seconds from Create until the console says `RUNNING`. That number is startup. This run joined an Endpoint that was already `RUNNING`, so startup is recorded as 0 seconds.
3. Run `uv run python homework1.py --startup-s SECONDS` from `code/`. The script waits until `GET /v1/models` answers (model load), then posts ten image requests, one car each.
4. Stop the Endpoint. It bills for the whole time the status is `RUNNING`, including idle time.

Each prompt keeps one studio sentence and changes only the car: red muscle coupe, blue sports car, white pickup, olive off-road buggy, gold roadster, purple panel van, lime concept car, black sedan, orange dune buggy, teal station wagon.

![Ten die-cast cars in one studio setup](01-consistent-media-generation-on-serverless-gpus/assets/homework1-cars.jpg)

## What was measured

Lesson 05 splits one run into time paid once and time paid per asset.

| Clock | This run |
|---|---|
| Startup, Create until `RUNNING` | 0 s. The Endpoint was already up. |
| Model load, `RUNNING` until `/v1/models` answered | 0.625 s. The weights were already on the GPU, so this is not a cold load. |
| Ten request times, seconds | 6.97, 2.80, 4.22, 3.82, 2.92, 3.37, 3.74, 2.89, 2.78, 2.78 |

The first request is slower. Question 6 uses the median, which is what `calculate_cost` uses.

```text
rate = 0.81 / 3600
t_gen = median(latency_s) = 3.144 s
c = rate × t_gen = $0.000708
F = rate × (startup + load) = $0.000141
cost at N = F/N + c
```

At N = 1000 the fixed part is about $0.00000014, so the projected cost is **$0.000708** per image.

A cold start of a few minutes would add a few cents to the whole run and still leave the per-image cost near $0.0007 at N = 1000. The ten requests themselves are about 36 seconds of GPU time, under one cent at $0.81 per hour. The invoice is higher if the Endpoint stays `RUNNING` after the last image. Billing → Usage is what was actually charged. The homework number is this projection.

## Answers

1. A set of ten 1:64 die-cast toy cars in one studio setup, a different body and color on each image, so the set looks like one collection.
2. `Efficient-Large-Model/Sana_1600M_1024px_diffusers`
3. Image
4. Endpoint
5. L40S
6. 3.144 seconds
7. 0.000708 USD
