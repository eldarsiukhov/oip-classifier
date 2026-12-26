# MNIST-12 · Open Inference Protocol v2

[![Build, test and publish](https://github.com/eldarsiukhov/oip-classifier/actions/workflows/image.yml/badge.svg)](https://github.com/eldarsiukhov/oip-classifier/actions/workflows/image.yml)

Сервис распознаёт рукописные цифры от 0 до 9. Веса [onnxmodelzoo/mnist-12](https://huggingface.co/onnxmodelzoo/mnist-12) входят в образ. Для запуска достаточно CPU, доступ в сеть после скачивания не требуется.

**Образ** — `ghcr.io/eldarsiukhov/oip-classifier:latest` · **платформа** — `linux/amd64` · **порт** — `8080` · **модель** — `mnist`, версия `1`.

[Отчёт о нагрузочном тестировании](REPORT.md) · [Пайплайн](.github/workflows/image.yml) · [Спецификация KServe](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md)

## Запуск

```bash
docker pull ghcr.io/eldarsiukhov/oip-classifier:latest
docker run -d --name mnist --cpus=4 --memory=16g -p 127.0.0.1:8080:8080 ghcr.io/eldarsiukhov/oip-classifier:latest
curl --retry 20 --retry-delay 1 --retry-all-errors -fsS http://127.0.0.1:8080/v2/health/ready
curl -fsS http://127.0.0.1:8080/v2/models/mnist
```

Контейнер работает от непривилегированного пользователя. Переменные окружения `PORT` и `WEB_CONCURRENCY` задают порт и число рабочих процессов Uvicorn. По умолчанию запускаются четыре процесса с одним потоком BLAS на процесс.

## Контракт HTTP/JSON

| Метод | Путь | Результат |
|---|---|---|
| GET | `/v2` | Название сервера, версия, расширения |
| GET | `/v2/health/live`, `/v2/health/ready` | Доступность и готовность |
| GET | `/v2/models/mnist` | Версия, платформа, сигнатуры тензоров |
| GET | `/v2/models/mnist/ready` | Готовность модели |
| POST | `/v2/models/mnist/infer` | Десять логитов, от цифры 0 до цифры 9 |

Для всех операций с моделью можно указать версию, например `/v2/models/mnist/versions/1/infer`. Для обнаружения модели также доступны `GET /v2/models` и `POST /v2/repository/index`.

Вход `image` — один полутоновый снимок, `FP32 [1,1,28,28]` в порядке NCHW. Для распознавания используйте светлую цифру на чёрном фоне с яркостями от 0 до 1. Принимаются плоский массив из 784 чисел и вложенный массив указанной формы. Выход `logits` имеет тип `FP32` и форму `[1,10]`. Индекс максимального значения соответствует классу. Если передать строку `id`, сервис вернёт её в ответе.

Пример запроса с синтетическим рисунком, построенный по метаданным сервиса, использует только стандартную библиотеку Python.

```python
import json
from urllib.request import urlopen, Request

url = "http://127.0.0.1:8080/v2/models/mnist"
model = json.load(urlopen(url))
image = [float(12 <= x <= 15 and 4 <= y <= 23) for y in range(28) for x in range(28)]
body = {"id": "demo", "inputs": [{**model["inputs"][0], "data": image}]}
req = Request(url + "/infer", json.dumps(body).encode(), {"Content-Type": "application/json"})
response = json.load(urlopen(req))
scores = response["outputs"][0]["data"]
print(response["id"], max(range(10), key=scores.__getitem__), scores)
```

Некорректный запрос возвращает HTTP 400, неизвестная модель или версия — 404, тело свыше 1 МиБ — 413. Описание ошибки находится в поле `error`. Проверяются типы, размерности, количество элементов, конечность значений и доступность запрошенного выхода.

## Воспроизведение

Для локальной сборки выполните `docker build -t mnist-local .` в корне репозитория и подставьте `mnist-local` в команду запуска. Для тестов HTTP нужен Python 3.9+ на стороне клиента.

```bash
python3 tests/contract.py
python3 tests/load.py --warmup 5 --seconds 20 --clients 1 4 16 32
docker run --rm --network none -v "$PWD/tests:/srv/tests:ro" ghcr.io/eldarsiukhov/oip-classifier:latest python tests/check_graph.py
```

Исходные зависимости перечислены в [requirements.in](requirements.in), точные версии с транзитивными зависимостями — в [requirements.txt](requirements.txt). FastAPI и Uvicorn обслуживают HTTP. ONNX проверяет структуру графа и загружает веса. Вычисления двух свёрток, ReLU, MaxPool и линейного слоя реализованы через NumPy, входящий в зависимости ONNX. Корректность проверяется по тестовой паре ONNX Model Zoo и независимым прогоном исходного графа через `onnx.reference.ReferenceEvaluator`.

Бинарный файл из [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist) идентичен [файлу на Hugging Face](https://huggingface.co/onnxmodelzoo/mnist-12/blob/main/mnist-12.onnx). При запуске проверяется SHA-256 `5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd`. Сведения о происхождении модели и данных находятся в [model/NOTICE](model/NOTICE).

## CI/CD

GitHub Actions собирает образ, ограничивает размер, проверяет вычисления, запускает контейнер с доступом к файловой системе только для чтения и тестирует API. При успешном прохождении тестов в основной ветке проверенный образ публикуется в GitHub Container Registry с тегами `latest` и полным SHA коммита. Pull request запускает проверки без публикации. Изменения только в отчётах и Markdown не пересобирают образ.

[Отдельная проверка поставки](https://github.com/eldarsiukhov/oip-classifier/actions/runs/51978462235) загружает образ на чистую машину с пустой конфигурацией Docker, повторяет тесты контракта и создаёт SBOM в формате SPDX JSON с помощью Syft. Манифест зависимостей доступен в артефактах этого запуска.
