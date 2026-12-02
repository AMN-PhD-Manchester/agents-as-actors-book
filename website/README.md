# Agents as Actors website

A small static Astro site for the book and its companion notebooks.

```sh
npm ci
npm run dev
```

Build locally with `npm run build`. GitHub Actions builds and publishes the site to GitHub Pages when changes reach `main`.

## GitHub Pages

The deployment workflow runs on pushes to `main` that change `website/` or the deployment workflow, and can also be started manually. Before the first deployment, set the repository's Pages source to **GitHub Actions**. The site is configured for `agents-as-actors.nenuadrian.com`; DNS for that subdomain must point to `nenuadrian.github.io` for the custom domain to resolve.
