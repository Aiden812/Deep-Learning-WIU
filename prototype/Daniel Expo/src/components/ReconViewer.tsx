/* The finished 3D model, in a web view. */
import { useState } from 'react';
import { Linking, Text, View } from 'react-native';
import WebView from 'react-native-webview';
import { R } from '../theme';
import { Action, s } from './ReconPanel';

export default function ReconViewer({url, height}: { url: string; height: number }) {
  const [error, setError] = useState('');
  return <>
    <View style={{ height, borderRadius: R.sm, overflow: 'hidden', backgroundColor: '#171513' }}>
      <WebView source={{uri: url}} style={{flex: 1}} allowsInlineMediaPlayback onError={() => setError('The embedded viewer could not load. Try opening it in your browser.')} />
    </View>
    {!!error && <Text accessibilityRole="alert" style={s.small}>{error}</Text>}
    <Action label="Open viewer in browser" onPress={() => { void Linking.openURL(url).catch(() => setError('Could not open a browser on this device.')); }} />
  </>;
}
