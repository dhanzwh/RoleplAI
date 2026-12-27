import React, { StrictMode, Component, ErrorInfo, ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.tsx';
import './index.css';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  error: Error | null;
}

class RootErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("[CRITICAL APP ERROR]", error, errorInfo);
  }

  handleReload = () => {
    if (typeof (window as any).__requestUserReload === "function") {
      (window as any).__requestUserReload();
    } else {
      window.location.reload();
    }
  };

  handleResetData = () => {
    if (confirm("Reset cache obrolan & pengaturan ke default untuk memulihkan aplikasi?")) {
      try {
        localStorage.clear();
        sessionStorage.clear();
      } catch (e) {
        console.warn("Storage clear warning:", e);
      }
      if (typeof (window as any).__requestUserReload === "function") {
        (window as any).__requestUserReload();
      } else {
        window.location.reload();
      }
    }
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#12080d] text-gray-100 flex items-center justify-center p-6">
          <div className="max-w-md w-full bg-[#1e0f18] border border-pink-900/40 rounded-2xl p-6 shadow-2xl text-center">
            <div className="w-12 h-12 rounded-full bg-pink-500/10 text-pink-400 mx-auto flex items-center justify-center mb-4 text-2xl font-bold">
              ⚠️
            </div>
            <h1 className="text-xl font-bold text-pink-300 mb-2">Terjadi Kendala Memuat Aplikasi</h1>
            <p className="text-xs text-gray-400 mb-4 leading-relaxed">
              Aplikasi mendeteksi error pada komponen. Anda dapat mencoba memuat ulang halaman atau mereset data lokal jika terjadi konflik cache.
            </p>
            {this.state.error?.message && (
              <div className="bg-[#140a10] border border-pink-950/60 rounded-lg p-3 text-[11px] font-mono text-pink-300/80 mb-5 text-left overflow-x-auto">
                {this.state.error.message}
              </div>
            )}
            <div className="flex gap-3">
              <button
                onClick={this.handleReload}
                className="flex-1 py-2.5 px-4 bg-pink-600 hover:bg-pink-700 text-white font-medium text-xs rounded-xl transition-colors cursor-pointer shadow-md"
              >
                Muat Ulang Halaman
              </button>
              <button
                onClick={this.handleResetData}
                className="flex-1 py-2.5 px-4 bg-[#2a1622] hover:bg-[#381e2e] text-pink-200 border border-pink-900/50 font-medium text-xs rounded-xl transition-colors cursor-pointer"
              >
                Reset Cache & Data
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

const rootEl = document.getElementById('root');
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <RootErrorBoundary>
        <App />
      </RootErrorBoundary>
    </StrictMode>,
  );
}
