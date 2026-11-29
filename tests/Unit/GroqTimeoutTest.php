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

use PapiAI\Core\Exception\TimeoutException;
use PapiAI\Core\Http\Timeouts;
use PapiAI\Core\Message;
use PapiAI\Groq\GroqProvider;
use PapiAI\Groq\Tests\Fixtures\UnresponsiveServer;

class GroqProviderElsewhere extends GroqProvider
{
    public string $address = '';

    protected function chatUrl(): string
    {
        return $this->address;
    }
}

function groqAt(string $address, Timeouts $timeouts): GroqProvider
{
    $provider = new GroqProviderElsewhere('test-key', timeouts: $timeouts);
    $provider->address = $address;

    return $provider;
}

describe('GroqProvider timeouts', function () {
    it('gives up on a server that never answers', function () {
        $server = new UnresponsiveServer('silent');
        $provider = groqAt($server->url, new Timeouts(connect: 1, total: 1, idle: 1));

        expect(fn () => $provider->chat([Message::user('Hi')]))
            ->toThrow(TimeoutException::class, 'The request to provider "groq" timed out');
    });

    it('gives up on a stream that stalls midway', function () {
        $server = new UnresponsiveServer('stalls');
        $provider = groqAt($server->url, new Timeouts(connect: 1, total: 1, idle: 1));

        expect(fn () => iterator_to_array($provider->stream([Message::user('Hi')]), false))
            ->toThrow(TimeoutException::class, 'The request to provider "groq" timed out');
    });

    it('lets a stream outlast the total for as long as it keeps talking', function () {
        $server = new UnresponsiveServer('drips');
        $provider = groqAt($server->url, new Timeouts(connect: 1, total: 1, idle: 3));
        $started = microtime(true);

        iterator_to_array($provider->stream([Message::user('Hi')]), false);

        expect(microtime(true) - $started)->toBeGreaterThan(2.0);
    });
});
