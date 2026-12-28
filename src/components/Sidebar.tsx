import React from 'react';
import {
  AlertCircle,
  BarChart3,
  Layers,
  MessageSquareText,
  Sprout,
  UploadCloud,
  X,
} from 'lucide-react';
import { ImportedFlags, ViewId } from '../types';

interface SidebarProps {
  activeView: ViewId;
  onSelectView: (view: ViewId) => void;
  imported: ImportedFlags;
  isOpenMobile: boolean;
  onCloseMobile: () => void;
}

const NAV_ITEMS: Array<{
  id: ViewId;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'overview', label: 'Ringkasan', icon: BarChart3 },
  { id: 'dataset', label: 'Distribusi Data', icon: Layers },
  { id: 'errors', label: 'Analisis Error', icon: AlertCircle },
  { id: 'predict', label: 'Coba Prediksi', icon: MessageSquareText },
  { id: 'artifacts', label: 'Impor Data', icon: UploadCloud },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activeView,
  onSelectView,
  imported,
  isOpenMobile,
  onCloseMobile,
}) => {
  const importedCount = Object.values(imported).filter(Boolean).length;

  const content = (
    <div className="flex h-full flex-col bg-sidebar text-sidebar-ink border-r border-sidebar-line">
      <div className="flex h-16 items-center justify-between px-5 border-b border-sidebar-line">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="h-8 w-8 rounded-full bg-accent text-accent-ink flex items-center justify-center shrink-0">
            <Sprout className="h-4.5 w-4.5" />
          </div>
          <div className="min-w-0">
            <span className="font-display text-sm font-bold tracking-tight text-white block truncate leading-tight">
              Sarana <span className="text-accent">Farm</span>
            </span>
            <span className="text-[10px] text-sidebar-muted block truncate leading-tight mt-0.5">
              Sentimen GRU &amp; DistilBERT
            </span>
          </div>
        </div>
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Tutup navigasi"
          className="lg:hidden inline-flex h-9 w-9 items-center justify-center rounded-full text-sidebar-muted hover:bg-sidebar-elevated hover:text-white"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav className="flex-1 px-4 py-5 space-y-1.5" aria-label="Menu utama">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelectView(item.id);
                onCloseMobile();
              }}
              className={`w-full flex items-center gap-3 px-4 py-2.5 rounded-full text-sm font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 ${
                active
                  ? 'bg-accent text-accent-ink font-semibold'
                  : 'text-sidebar-muted hover:bg-sidebar-elevated hover:text-white'
              }`}
            >
              <Icon
                className={`h-4.5 w-4.5 shrink-0 ${
                  active ? 'text-accent-ink' : 'text-sidebar-muted'
                }`}
              />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="px-6 py-4 border-t border-sidebar-line text-xs">
        <div className="flex items-center justify-between gap-2">
          <span className="font-medium text-white truncate">
            {importedCount > 0 ? `${importedCount} berkas aktif` : 'Data contoh aktif'}
          </span>
          {importedCount > 0 && (
            <span className="inline-flex h-5 min-w-5 items-center justify-center rounded-full bg-coral px-1.5 text-[10px] font-bold text-white tabular-nums">
              {importedCount}
            </span>
          )}
        </div>
        <div className="text-sidebar-muted mt-0.5">
          Tema Farm · GRU &amp; DistilBERT
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-20 lg:block lg:w-60">
        {content}
      </aside>

      {isOpenMobile && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <div
            className="absolute inset-0 bg-ink/45 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative h-full w-60 max-w-[80vw] shadow-2xl">
            {content}
          </aside>
        </div>
      )}
    </>
  );
};
