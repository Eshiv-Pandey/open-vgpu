{{/*
Common labels applied to all chart resources for clean Helm ownership, upgrades, and rollbacks.
*/}}
{{- define "open-vgpu.selectorLabels" -}}
app.kubernetes.io/name: open-vgpu
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{- define "open-vgpu.labels" -}}
{{ include "open-vgpu.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | quote }}
{{- end -}}

{{/*
Resolve a container image reference supporting:
  1. Air-gapped registry override via global.imageRegistry
  2. Backward-compatible registry-prefixed image.repository values (e.g. ghcr.io/org/repo)
  3. Immutable digest pinning via digest ("sha256:...") taking precedence over tag
Expected context dict: (dict "global" .Values.global "image" .Values.image "fallbackTag" .Chart.AppVersion)
*/}}
{{- define "open-vgpu.resolveImage" -}}
{{- $global := .global | default dict -}}
{{- $img := .image | default dict -}}
{{- $repo := trim ($img.repository | default "") -}}
{{- if not $repo -}}
{{- fail "image.repository must not be empty" -}}
{{- end -}}
{{- $registry := trim ($img.registry | default "") -}}
{{- $parts := splitList "/" $repo -}}
{{- $first := index $parts 0 -}}
{{- $repoHasRegistry := and (gt (len $parts) 1) (or (contains "." $first) (contains ":" $first) (eq $first "localhost")) -}}
{{- $repoPath := $repo -}}
{{- if $repoHasRegistry -}}
{{- if not $registry -}}
{{- $registry = $first -}}
{{- end -}}
{{- $repoPath = join "/" (slice $parts 1) -}}
{{- end -}}
{{- if $global.imageRegistry -}}
{{- $registry = trimSuffix "/" (trim $global.imageRegistry) -}}
{{- end -}}
{{- $fullRepo := $repoPath -}}
{{- if $registry -}}
{{- $fullRepo = printf "%s/%s" (trimSuffix "/" $registry) $repoPath -}}
{{- end -}}
{{- $digest := trim ($img.digest | default "") -}}
{{- if $digest -}}
{{- if not (hasPrefix "sha256:" $digest) -}}
{{- fail (printf "image.digest must start with 'sha256:', got %q" $digest) -}}
{{- end -}}
{{- printf "%s@%s" $fullRepo $digest -}}
{{- else -}}
{{- $tag := trim (toString ($img.tag | default .fallbackTag)) -}}
{{- printf "%s:%s" $fullRepo $tag -}}
{{- end -}}
{{- end -}}

{{- define "open-vgpu.image" -}}
{{- include "open-vgpu.resolveImage" (dict "global" .Values.global "image" .Values.image "fallbackTag" .Chart.AppVersion) -}}
{{- end -}}

{{- define "open-vgpu.initImage" -}}
{{- if and .Values.initImage .Values.initImage.repository -}}
{{- $merged := dict "registry" (.Values.initImage.registry | default .Values.image.registry) "repository" .Values.initImage.repository "tag" (.Values.initImage.tag | default .Values.image.tag) "digest" (.Values.initImage.digest | default "") -}}
{{- include "open-vgpu.resolveImage" (dict "global" .Values.global "image" $merged "fallbackTag" .Chart.AppVersion) -}}
{{- else -}}
{{- include "open-vgpu.image" . -}}
{{- end -}}
{{- end -}}

{{- define "open-vgpu.initImagePullPolicy" -}}
{{- if and .Values.initImage .Values.initImage.pullPolicy -}}
{{- .Values.initImage.pullPolicy -}}
{{- else -}}
{{- .Values.image.pullPolicy -}}
{{- end -}}
{{- end -}}

{{- define "open-vgpu.imagePullSecrets" -}}
{{- $secrets := list -}}
{{- if and .Values.global .Values.global.imagePullSecrets -}}
{{- range .Values.global.imagePullSecrets -}}
{{- if kindIs "string" . -}}
{{- $secrets = append $secrets (dict "name" .) -}}
{{- else -}}
{{- $secrets = append $secrets . -}}
{{- end -}}
{{- end -}}
{{- end -}}
{{- range (.Values.imagePullSecrets | default list) -}}
{{- if kindIs "string" . -}}
{{- $secrets = append $secrets (dict "name" .) -}}
{{- else -}}
{{- $secrets = append $secrets . -}}
{{- end -}}
{{- end -}}
{{- if gt (len $secrets) 0 -}}
imagePullSecrets:
{{- toYaml $secrets | nindent 2 }}
{{- end -}}
{{- end -}}
