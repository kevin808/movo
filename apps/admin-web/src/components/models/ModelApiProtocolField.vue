<script setup lang="ts">
import type { ChatApiProtocol } from '@/api/models';
import { t } from '@/composables/i18n';

const protocol = defineModel<ChatApiProtocol>({ required: true });
const options: { label: string; value: ChatApiProtocol }[] = [
  { label: 'Chat Completions', value: 'chat_completions' },
  { label: 'Responses API', value: 'responses' },
];
</script>

<template>
  <n-form-item :label="t('model.chatApiProtocol')">
    <n-select v-model:value="protocol" :options="options" />
  </n-form-item>
</template>
