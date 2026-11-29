<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

namespace PapiAI\Groq;

use Generator;
use PapiAI\Core\Contracts\NamedToolSelectableInterface;
use PapiAI\Core\Contracts\ProviderInterface;
use PapiAI\Core\Effort;
use PapiAI\Core\Exception\AuthenticationException;
use PapiAI\Core\Exception\ProviderException;
use PapiAI\Core\Exception\RateLimitException;
use PapiAI\Core\Exception\UnknownEffortException;
use PapiAI\Core\Http\Timeouts;
use PapiAI\Core\Message;
use PapiAI\Core\Response;
use PapiAI\Core\Role;
use PapiAI\Core\Schema\WireSchema;
use PapiAI\Core\StreamChunk;
use PapiAI\Core\ToolCall;
use PapiAI\Core\ToolChoice;
use RuntimeException;

/**
 * Groq API provider for PapiAI.
 *
 * Bridges PapiAI's core types with the Groq Cloud API (OpenAI-compatible format),
 * handling format conversion. Powered by Groq's LPU (Language Processing Unit)
 * inference hardware for ultra-low-latency responses. Supports chat completions,
 * streaming, tool use, vision, and structured output. Authentication via Bearer token.
 * All HTTP via ext-curl.
 *
 * Supported models include:
 * - llama-3.3-70b-versatile (general purpose)
 * - llama-3.1-8b-instant (fast inference)
 * - mixtral-8x7b-32768 (Mixtral)
 *
 * @see https://console.groq.com/docs/api-reference *
 * The neutral effort option maps to reasoning_effort on the gpt-oss models. The rest of the
 * catalogue is third-party and controls reasoning differently or not at all, so the option is
 * left off there rather than guessed at.
 */
class GroqProvider implements ProviderInterface, NamedToolSelectableInterface
{
    private const API_URL = 'https://api.groq.com/openai/v1/chat/completions';

    public const MODEL_GPT_OSS_120B = GroqModel::GptOss120b->value;
    public const MODEL_GPT_OSS_20B = GroqModel::GptOss20b->value;

    /** @deprecated Decommissioned 16 August 2026. Use MODEL_GPT_OSS_120B. */
    public const MODEL_LLAMA_3_3_70B = GroqModel::Llama33Versatile->value;
    /** @deprecated Decommissioned 16 August 2026. Use MODEL_GPT_OSS_20B. */
    public const MODEL_LLAMA_3_1_8B = GroqModel::Llama31Instant->value;
    /** @deprecated Decommissioned 20 March 2025; requests fail. */
    public const MODEL_MIXTRAL_8X7B = GroqModel::Mixtral8x7b->value;

    /**
     * Create a new Groq provider instance.
     *
     * @param string $apiKey       Groq API key for Bearer token authentication
     * @param string $defaultModel Default model identifier for chat requests
     * @param int    $defaultMaxTokens Default maximum tokens for responses
     * @param Timeouts $timeouts How long to wait on the network
     */
    public function __construct(
        private readonly string $apiKey,
        private readonly string $defaultModel = self::MODEL_GPT_OSS_120B,
        private readonly int $defaultMaxTokens = 4096,
        private readonly ?Effort $defaultEffort = null,
        private readonly Timeouts $timeouts = new Timeouts(),
    ) {
    }

    /**
     * Send a chat completion request to the Groq API.
     *
     * @param Message[] $messages Conversation messages to send
     * @param array     $options  Options: model, maxTokens, temperature, stopSequences, outputSchema,
     *   tools, toolChoice
     *
     * @return Response The parsed API response
     *
     * @throws AuthenticationException When the API key is invalid
     * @throws RateLimitException      When the rate limit is exceeded
     * @throws ProviderException       When the API returns an error
     */
    public function chat(array $messages, array $options = []): Response
    {
        $payload = $this->buildPayload($messages, $options);
        $response = $this->request($payload);

        return Response::fromOpenAI($response, $messages);
    }

    /**
     * Stream a chat completion response from the Groq API.
     *
     * Yields StreamChunk objects as server-sent events are received.
     *
     * @param Message[] $messages Conversation messages to send
     * @param array     $options  Options: model, maxTokens, temperature, stopSequences, outputSchema, tools
     *
     * @return iterable<StreamChunk> Stream of response chunks
     */
    public function stream(array $messages, array $options = []): iterable
    {
        $payload = $this->buildPayload($messages, $options);
        $payload['stream'] = true;

        foreach ($this->streamRequest($payload) as $event) {
            $delta = $event['choices'][0]['delta'] ?? [];
            if (isset($delta['content'])) {
                yield new StreamChunk($delta['content']);
            }
            if (($event['choices'][0]['finish_reason'] ?? null) !== null) {
                yield new StreamChunk('', isComplete: true);
            }
        }
    }

    /**
     * Indicates that Groq supports tool/function calling.
     */
    public function supportsTool(): bool
    {
        return true;
    }

    /**
     * Indicates that Groq supports vision/image inputs.
     */
    public function supportsVision(): bool
    {
        return true;
    }

    /**
     * Indicates that Groq supports structured JSON output via json_schema.
     */
    public function supportsStructuredOutput(): bool
    {
        return true;
    }

    /**
     * Return the provider identifier.
     */
    public function getName(): string
    {
        return 'groq';
    }

    /**
     * Build the API request payload.
     */
    private function buildPayload(array $messages, array $options): array
    {
        $apiMessages = [];

        foreach ($messages as $message) {
            if ($message instanceof Message) {
                $apiMessages[] = $this->convertMessage($message);
            }
        }

        $payload = [
            'model' => $options['model'] ?? $this->defaultModel,
            'messages' => $apiMessages,
        ];

        if (isset($options['maxTokens'])) {
            $payload['max_tokens'] = $options['maxTokens'];
        }

        if (isset($options['temperature'])) {
            $payload['temperature'] = $options['temperature'];
        }

        if (isset($options['stopSequences'])) {
            $payload['stop'] = $options['stopSequences'];
        }

        // Handle structured output / JSON mode
        if (isset($options['outputSchema'])) {
            $payload['response_format'] = [
                'type' => 'json_schema',
                'json_schema' => [
                    'name' => 'response',
                    'schema' => (new WireSchema($options['outputSchema']))->toArray(),
                ],
            ];
        }

        // Handle tools
        if (isset($options['tools']) && !empty($options['tools'])) {
            $payload['tools'] = $this->convertTools($options['tools']);
        }

        // Forced tool choice (OpenAI-compatible). Validation lives in core and throws before any HTTP call.
        if (isset($options['toolChoice'])) {
            $choice = ToolChoice::fromOption($options['toolChoice'], $options['tools'] ?? []);

            if (!empty($options['tools'])) {
                $payload['tool_choice'] = $choice->toolName !== null
                    ? ['type' => 'function', 'function' => ['name' => $choice->toolName]]
                    : match ($choice->mode) {
                        ToolChoice::NONE => 'none',
                        ToolChoice::REQUIRED => 'required',
                        default => 'auto',
                    };
            }
        }

        // Reasoning effort, which on Groq is a property of the hosted model rather than of Groq.
        // Only the gpt-oss family takes reasoning_effort; the rest of the catalogue either uses a
        // different control or none, so the option is left off rather than guessed at.
        $effort = $this->effortFor($options);
        $model = (string) ($options['model'] ?? $this->defaultModel);

        if ($effort !== null && str_contains($model, 'gpt-oss')) {
            $payload['reasoning_effort'] = $effort->nearestOf([Effort::Low, Effort::Medium, Effort::High])->value;
        }

        return $payload;
    }

    /**
     * The effort this request asks for: the per-call option, else the provider default.
     *
     * @param array<string, mixed> $options The caller's request options
     *
     * @throws UnknownEffortException When the level is not one core defines
     */
    private function effortFor(array $options): ?Effort
    {
        if (!isset($options['effort'])) {
            return $this->defaultEffort;
        }

        $level = (string) $options['effort'];

        return Effort::tryFrom($level) ?? throw new UnknownEffortException($level);
    }

    /**
     * Convert a Message to OpenAI-compatible API format.
     */
    private function convertMessage(Message $message): array
    {
        $apiMessage = [
            'role' => $this->convertRole($message->role),
        ];

        if ($message->isTool()) {
            $apiMessage['role'] = 'tool';
            $apiMessage['content'] = $message->content;
            $apiMessage['tool_call_id'] = $message->toolCallId;
        } elseif ($message->hasToolCalls()) {
            $apiMessage['content'] = $message->getText() ?: null;
            $apiMessage['tool_calls'] = array_map(function (ToolCall $tc) {
                return [
                    'id' => $tc->id,
                    'type' => 'function',
                    'function' => [
                        'name' => $tc->name,
                        'arguments' => $tc->argumentsAsJson(),
                    ],
                ];
            }, $message->toolCalls);
        } elseif (is_array($message->content)) {
            $apiMessage['content'] = $this->convertMultimodalContent($message->content);
        } else {
            $apiMessage['content'] = $message->content;
        }

        return $apiMessage;
    }

    /**
     * Convert multimodal content to OpenAI-compatible format.
     */
    private function convertMultimodalContent(array $content): array
    {
        $parts = [];

        foreach ($content as $part) {
            if ($part['type'] === 'text') {
                $parts[] = ['type' => 'text', 'text' => $part['text']];
            } elseif ($part['type'] === 'image') {
                $source = $part['source'];
                if ($source['type'] === 'url') {
                    $parts[] = [
                        'type' => 'image_url',
                        'image_url' => ['url' => $source['url']],
                    ];
                } else {
                    $parts[] = [
                        'type' => 'image_url',
                        'image_url' => [
                            'url' => "data:{$source['media_type']};base64,{$source['data']}",
                        ],
                    ];
                }
            }
        }

        return $parts;
    }

    /**
     * Convert tools from PapiAI format to OpenAI-compatible format.
     */
    private function convertTools(array $tools): array
    {
        $openaiTools = [];

        foreach ($tools as $tool) {
            if (is_array($tool)) {
                $openaiTools[] = [
                    'type' => 'function',
                    'function' => [
                        'name' => $tool['name'],
                        'description' => $tool['description'],
                        'parameters' => (new WireSchema($tool['input_schema'] ?? $tool['parameters'] ?? ['type' => 'object']))->toArray(),
                    ],
                ];
            }
        }

        return $openaiTools;
    }

    /**
     * Convert Role to OpenAI-compatible role string.
     */
    private function convertRole(Role $role): string
    {
        return match ($role) {
            Role::System => 'system',
            Role::User => 'user',
            Role::Assistant => 'assistant',
            Role::Tool => 'tool',
        };
    }

    /**
     * The URL chat and streaming post to. Protected so a test double can point it elsewhere.
     */
    protected function chatUrl(): string
    {
        return self::API_URL;
    }

    /**
     * Send a synchronous POST request to the Groq API.
     *
     * @param array $payload The JSON-serializable request body
     *
     * @return array The decoded JSON response
     *
     * @throws RuntimeException        When the cURL request fails
     * @throws AuthenticationException When the API key is invalid
     * @throws RateLimitException      When the rate limit is exceeded
     * @throws ProviderException       When the API returns an error
     */
    protected function request(array $payload): array
    {
        $ch = curl_init($this->chatUrl());

        curl_setopt_array($ch, [
            CURLOPT_POST => true,
            CURLOPT_POSTFIELDS => json_encode($payload),
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_HTTPHEADER => [
                'Content-Type: application/json',
                'Authorization: Bearer ' . $this->apiKey,
            ],
        ]);
        $this->timeouts->applyTo($ch);

        $response = curl_exec($ch);
        $this->timeouts->throwIfTimedOut($ch, $this->getName());
        $httpCode = curl_getinfo($ch, CURLINFO_HTTP_CODE);
        $error = curl_error($ch);

        if ($error !== '') {
            throw new RuntimeException("Groq API request failed: {$error}");
        }

        $data = json_decode($response, true);

        if ($httpCode >= 400) {
            $this->throwForStatusCode($httpCode, $data);
        }

        return $data;
    }

    /**
     * Map HTTP error status codes to the appropriate PapiAI exception.
     *
     * @param int        $httpCode The HTTP response status code
     * @param array|null $data     The decoded error response body
     *
     * @throws AuthenticationException For 401 responses
     * @throws RateLimitException      For 429 responses
     * @throws ProviderException       For all other error responses
     */
    protected function throwForStatusCode(int $httpCode, ?array $data): never
    {
        $errorMessage = $data['error']['message'] ?? 'Unknown error';

        if ($httpCode === 401) {
            throw new AuthenticationException(
                $this->getName(),
                $httpCode,
                $data,
            );
        }

        if ($httpCode === 429) {
            throw new RateLimitException(
                $this->getName(),
                statusCode: $httpCode,
                responseBody: $data,
            );
        }

        throw new ProviderException(
            "Groq API error ({$httpCode}): {$errorMessage}",
            $this->getName(),
            $httpCode,
            $data,
        );
    }

    /**
     * Send a streaming POST request and yield parsed SSE events.
     *
     * Buffers the full response then parses server-sent events line by line.
     *
     * @param array $payload The JSON-serializable request body with stream=true
     *
     * @return Generator<int, array> Yields decoded JSON event data from each SSE data line
     */
    protected function streamRequest(array $payload): Generator
    {
        $ch = curl_init($this->chatUrl());

        $buffer = '';
        curl_setopt_array($ch, [
            CURLOPT_POST => true,
            CURLOPT_POSTFIELDS => json_encode($payload),
            CURLOPT_HTTPHEADER => [
                'Content-Type: application/json',
                'Authorization: Bearer ' . $this->apiKey,
            ],
            CURLOPT_WRITEFUNCTION => function ($ch, $data) use (&$buffer) {
                $buffer .= $data;

                return strlen($data);
            },
        ]);
        $this->timeouts->applyToStream($ch);

        curl_exec($ch);
        $this->timeouts->throwIfTimedOut($ch, $this->getName());

        yield from $this->eventsIn((int) curl_getinfo($ch, CURLINFO_HTTP_CODE), curl_error($ch), $buffer);
    }

    /**
     * The events of a streamed response, or the failure that came in their place: a request
     * that never reached the API, or one it refused.
     *
     * @return Generator<int, array<array-key, mixed>>
     */
    protected function eventsIn(int $httpCode, string $transportError, string $body): Generator
    {
        if ($transportError !== '') {
            throw new RuntimeException("Groq API request failed: {$transportError}");
        }

        if ($httpCode >= 400) {
            $refusal = json_decode($body, true);
            $this->throwForStatusCode($httpCode, is_array($refusal) ? $refusal : null);
        }

        foreach (explode("\n", $body) as $line) {
            $line = trim($line);

            if (!str_starts_with($line, 'data: ')) {
                continue;
            }

            $json = substr($line, 6);

            if ($json === '[DONE]') {
                break;
            }

            $event = json_decode($json, true);

            if (is_array($event)) {
                yield $event;
            }
        }
    }
}
