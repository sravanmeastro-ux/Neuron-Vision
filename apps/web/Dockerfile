# Test-stack image for the Next.js app (web UI + API routes).
# Not a public deploy: DEV_AUTH_BYPASS is baked on, so every visitor is the
# same fully-credited account and Clerk is never constructed.
#
# Built from the REPO ROOT, not this directory:
#   docker build -f apps/web/Dockerfile -t neuronvision-web .
# Or via compose:
#   docker compose up -d --build
#
# Runtime does NOT run `prisma migrate deploy` or `db push` on boot - this
# project doesn't have a committed prisma/migrations/ directory yet (schema
# changes go out via `npm run db:push`). Apply schema changes to the target
# database yourself before/independently of rolling this image out.
#
# Required at runtime (see apps/web/.env.example): DATABASE_URL, S3_*,
# WORKER_BASE_URL, WORKER_INTERNAL_TOKEN, NEXT_PUBLIC_SITE_URL. Clerk is not
# required while DEV_AUTH_BYPASS=true. Stripe is both-or-neither.

FROM node:22-bookworm-slim AS base
# Prisma's query engine needs libssl at runtime; Debian slim doesn't ship it.
RUN apt-get update && apt-get install -y --no-install-recommends \
        openssl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /repo


FROM base AS deps
# Manifests only, so this layer (the slow one) only invalidates when
# dependencies actually change. schema.prisma has to be here too: installing
# runs the workspace's `postinstall` (`prisma generate`), which fails without
# it.
COPY package.json ./
COPY apps/web/package.json apps/web/package.json
COPY apps/web/prisma/schema.prisma apps/web/prisma/schema.prisma
# Deliberately not `npm ci`, and deliberately not copying package-lock.json
# in here: it was generated on Windows, and npm only wrote a lockfile entry
# for the Windows build of Tailwind's native lightningcss dependency - there
# is no linux-x64-gnu entry in it at all. `npm ci` fails outright on that;
# plain `npm install` *with* the lockfile present silently skips reinstalling
# the missing optional platform package instead of fetching it, so the app
# builds fine but fails at runtime trying to load a binary that was never
# installed. `--package-lock=false` makes npm ignore the lockfile for
# resolution entirely and pick native optional deps for whatever platform
# it's actually running on (still pinned to the versions in package.json).
RUN npm install --package-lock=false \
    && mkdir -p apps/web/node_modules


FROM base AS builder
COPY package.json ./
COPY --from=deps /repo/node_modules ./node_modules
COPY apps/web ./apps/web
# Workspace install may nest prisma generate / lightningcss under apps/web.
# Overlay after the source copy so .dockerignore's node_modules exclusion
# cannot wipe them.
COPY --from=deps /repo/apps/web/node_modules ./apps/web/node_modules

# next build reads server env eagerly in a few places (lib/env.ts, and
# module-scope `new PrismaClient()` in lib/db.ts). DEV_AUTH_BYPASS must be
# true *at build* so middleware/layout compile with Clerk unmounted — Next
# inlines that flag into the edge bundle.
ARG NEXT_PUBLIC_SITE_URL=http://localhost:3000
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    DATABASE_URL="postgresql://build:build@localhost:5432/build" \
    S3_ENDPOINT="http://localhost:9000" \
    S3_BUCKET="build" \
    S3_ACCESS_KEY_ID="build" \
    S3_SECRET_ACCESS_KEY="build" \
    WORKER_BASE_URL="http://localhost:8000" \
    WORKER_INTERNAL_TOKEN="build-time-placeholder-value-not-used-at-runtime" \
    NEXT_PUBLIC_SITE_URL=${NEXT_PUBLIC_SITE_URL} \
    DEV_AUTH_BYPASS="true"

RUN npm run build --workspace=apps/web

# Prisma's query engine is a native binary that file tracing often misses.
# Copy any engines npm generated into the standalone tree so runtime can load
# them without a full node_modules.
RUN node -e "\
const fs=require('fs');const path=require('path');\
function walk(d,acc=[]){\
  if(!fs.existsSync(d)) return acc;\
  for(const e of fs.readdirSync(d,{withFileTypes:true})){\
    const f=path.join(d,e.name);\
    if(e.isDirectory()&&e.name!=='.cache') walk(f,acc);\
    else if(/query_engine|libquery_engine/.test(e.name)) acc.push(f);\
  }\
  return acc;\
}\
const dest='/repo/apps/web/.next/standalone';\
for (const src of walk('/repo/node_modules').concat(walk('/repo/apps/web/node_modules'))) {\
  const out=path.join(dest, path.relative('/repo', src));\
  fs.mkdirSync(path.dirname(out),{recursive:true});\
  fs.copyFileSync(src,out);\
}"


FROM base AS runner
ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    HOSTNAME=0.0.0.0 \
    PORT=3000 \
    DEV_AUTH_BYPASS=true

RUN groupadd --system --gid 1001 nodejs \
    && useradd --system --uid 1001 --gid nodejs nextjs

# next build runs with apps/web as cwd, so its output lives at
# apps/web/.next, not /repo/.next. The standalone tree inside it mirrors the
# monorepo layout - root node_modules plus apps/web/server.js. Static assets
# and public/ aren't included in `standalone` and have to be copied in
# separately (documented Next.js behavior).
COPY --from=builder --chown=nextjs:nodejs /repo/apps/web/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /repo/apps/web/.next/static ./apps/web/.next/static
COPY --from=builder --chown=nextjs:nodejs /repo/apps/web/public ./apps/web/public

USER nextjs
EXPOSE 3000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD node -e "require('http').get('http://127.0.0.1:3000/', r => process.exit(r.statusCode < 500 ? 0 : 1)).on('error', () => process.exit(1))"

CMD ["node", "apps/web/server.js"]
