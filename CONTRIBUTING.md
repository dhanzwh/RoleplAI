# Contributing

Thanks for taking an interest in RoleplAI.

## Before opening a change

1. Check existing issues and recent commits to avoid duplicating work.
2. Keep pull requests focused and explain the user-facing impact.
3. Preserve existing session, message, and backup compatibility. Include a migration when a format change is unavoidable.
4. Avoid adding unbounded background work, polling, or eager hydration. Mobile browser performance is a first-class concern.

## Local workflow

```bash
npm install
npm run lint
npm run build
```

If a change affects runtime behavior, describe how it was tested and mention any areas that could not be tested.

## Code guidelines

- Use TypeScript types for application data and public module interfaces.
- Clean up timers, event listeners, streams, and audio resources when their owner is no longer active.
- Keep expensive memory/vector operations scoped to the active session where possible.
- Do not commit API keys, OAuth credentials, user chat exports, or local environment files.

## Pull request checklist

- [ ] The change has a clear purpose and scope.
- [ ] Existing user data remains compatible.
- [ ] Mobile behavior and resource usage were considered.
- [ ] `npm run lint` passes.
- [ ] `npm run build` passes.
- [ ] Documentation is updated where needed.
