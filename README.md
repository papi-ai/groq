# PapiAI Groq Provider

[![CI](https://github.com/papi-ai/groq/workflows/CI/badge.svg)](https://github.com/papi-ai/groq/actions?query=workflow%3ACI) [![Latest Version](https://img.shields.io/packagist/v/papi-ai/groq.svg)](https://packagist.org/packages/papi-ai/groq) [![Total Downloads](https://img.shields.io/packagist/dt/papi-ai/groq.svg)](https://packagist.org/packages/papi-ai/groq) [![PHP Version](https://img.shields.io/packagist/php-v/papi-ai/groq.svg)](https://packagist.org/packages/papi-ai/groq) [![License](https://img.shields.io/packagist/l/papi-ai/groq.svg)](https://packagist.org/packages/papi-ai/groq)

Groq provider for [PapiAI](https://github.com/papi-ai/papi-core) - A simple but powerful PHP library for building AI agents.

## Installation

```bash
composer require papi-ai/groq
```

## Usage

```php
use PapiAI\Core\Agent;
use PapiAI\Groq\GroqProvider;

$provider = new GroqProvider(
    apiKey: $_ENV['GROQ_API_KEY'],
);

$agent = new Agent(
    provider: $provider,
    instructions: 'You are a helpful assistant.',
);

$response = $agent->run('Hello!');
echo $response->text;
```

## Available Models

```php
GroqProvider::MODEL_GPT_OSS_120B  // 'openai/gpt-oss-120b' (default)
GroqProvider::MODEL_GPT_OSS_20B   // 'openai/gpt-oss-20b' (fast)
```

The Llama and Mixtral constants are still shipped but deprecated. Mixtral was decommissioned on 20 March 2025, and both Llama models are decommissioned on **16 August 2026**.


## Features

- Ultra-fast inference via Groq LPU
- Tool/function calling
- Streaming support

## Timeouts

A call is given up on after 10 seconds without a connection, or 600 seconds in all. A stream has
no total: it is given up on after 300 seconds of silence instead, so a long answer is never cut for
being long. Either way the provider throws `PapiAI\Core\Exception\TimeoutException`, a
`ProviderException`.

```php
use PapiAI\Core\Http\Timeouts;
use PapiAI\Groq\GroqProvider;

$provider = new GroqProvider(
    apiKey: $apiKey,
    timeouts: new Timeouts(connect: 5, total: 120, idle: 60),
);
```

By name, the settings are `connect_timeout`, `timeout` and `stream_idle_timeout`, in seconds.

The requests themselves go through core's `TransportInterface`. Pass `transport:` to the constructor
to stand in for the network in a test; see
[The Transport](https://github.com/papi-ai/papi-core#the-transport) in papi-core.

## Creating It by Name

An application that picks its provider from configuration can build this one without naming
its class:

```php
use PapiAI\Core\Factory\ComposerDiscovery;
use PapiAI\Core\Factory\ProviderRegistry;

$registry = new ProviderRegistry(new ComposerDiscovery());

$provider = $registry->create('groq', [
    'api_key' => $_ENV['GROQ_API_KEY'],
]);
```

It takes `api_key` (required), `model`, `max_tokens` and `effort`. Anything it is not given falls
back to the constructor's defaults, and a missing or unknown setting throws `ConfigurationException`
before any request is made.

## License

MIT
