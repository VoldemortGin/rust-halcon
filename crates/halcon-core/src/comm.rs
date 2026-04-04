//! Communication utilities: TCP client/server and serial port configuration
//!
//! TCP uses only `std::net` (no external dependencies).
//! Serial port is defined as a configuration struct (actual I/O would require the
//! `serialport` crate).

use crate::error::{HResult, HalconError};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};

/// TCP client for sending/receiving data.
pub struct TcpClient {
    stream: TcpStream,
}

impl TcpClient {
    /// Connect to a TCP server at the given address (e.g. "127.0.0.1:8080").
    pub fn connect(address: &str) -> HResult<Self> {
        let stream = TcpStream::connect(address)?;
        Ok(Self { stream })
    }

    /// Construct from an already-connected TcpStream.
    pub(crate) fn from_stream(stream: TcpStream) -> Self {
        Self { stream }
    }

    /// Send raw bytes. Returns the number of bytes written.
    pub fn send(&mut self, data: &[u8]) -> HResult<usize> {
        let n = self.stream.write(data)?;
        self.stream.flush()?;
        Ok(n)
    }

    /// Receive raw bytes into the provided buffer. Returns the number of bytes read.
    pub fn receive(&mut self, buffer: &mut [u8]) -> HResult<usize> {
        let n = self.stream.read(buffer)?;
        Ok(n)
    }

    /// Send a UTF-8 string. Prefixes the message with a 4-byte big-endian length header.
    pub fn send_string(&mut self, msg: &str) -> HResult<()> {
        let bytes = msg.as_bytes();
        let len = bytes.len() as u32;
        self.stream.write_all(&len.to_be_bytes())?;
        self.stream.write_all(bytes)?;
        self.stream.flush()?;
        Ok(())
    }

    /// Receive a UTF-8 string. Expects a 4-byte big-endian length header followed by the payload.
    pub fn receive_string(&mut self) -> HResult<String> {
        let mut len_buf = [0u8; 4];
        self.stream.read_exact(&mut len_buf)?;
        let len = u32::from_be_bytes(len_buf) as usize;

        if len > 64 * 1024 * 1024 {
            return Err(HalconError::InvalidParameter(format!(
                "receive_string: message length {} exceeds 64MB limit",
                len
            )));
        }

        let mut buf = vec![0u8; len];
        self.stream.read_exact(&mut buf)?;
        String::from_utf8(buf)
            .map_err(|e| HalconError::Other(format!("Invalid UTF-8: {}", e)))
    }

    /// Close the connection (consumes self).
    pub fn close(self) {
        drop(self.stream);
    }
}

/// TCP server that listens for incoming connections.
pub struct TcpServer {
    listener: TcpListener,
}

impl TcpServer {
    /// Bind to the given address (e.g. "0.0.0.0:8080" or "127.0.0.1:0" for auto port).
    pub fn bind(address: &str) -> HResult<Self> {
        let listener = TcpListener::bind(address)?;
        Ok(Self { listener })
    }

    /// Accept one incoming connection, returning a TcpClient wrapping the new stream.
    pub fn accept(&self) -> HResult<TcpClient> {
        let (stream, _addr) = self.listener.accept()?;
        Ok(TcpClient::from_stream(stream))
    }

    /// Return the local address this server is bound to.
    pub fn local_addr(&self) -> HResult<String> {
        let addr = self.listener.local_addr()?;
        Ok(addr.to_string())
    }
}

/// Configuration for a serial port connection.
///
/// This is a placeholder struct. Actual serial I/O requires the `serialport` crate.
#[derive(Debug, Clone)]
pub struct SerialConfig {
    /// Serial port name (e.g. "/dev/ttyUSB0" or "COM3").
    pub port: String,
    /// Baud rate (e.g. 9600, 115200).
    pub baud_rate: u32,
    /// Data bits (typically 7 or 8).
    pub data_bits: u8,
    /// Stop bits (1 or 2).
    pub stop_bits: u8,
    /// Parity mode: "none", "odd", or "even".
    pub parity: String,
}

impl SerialConfig {
    /// Create a new serial port configuration.
    pub fn new(port: &str, baud_rate: u32) -> Self {
        Self {
            port: port.to_string(),
            baud_rate,
            data_bits: 8,
            stop_bits: 1,
            parity: "none".to_string(),
        }
    }

    /// Set data bits (builder pattern).
    pub fn with_data_bits(mut self, bits: u8) -> Self {
        self.data_bits = bits;
        self
    }

    /// Set stop bits (builder pattern).
    pub fn with_stop_bits(mut self, bits: u8) -> Self {
        self.stop_bits = bits;
        self
    }

    /// Set parity (builder pattern).
    pub fn with_parity(mut self, parity: &str) -> Self {
        self.parity = parity.to_string();
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn test_tcp_loopback() {
        // Bind to a random port on loopback
        let server = TcpServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();

        let handle = thread::spawn(move || {
            let mut client = server.accept().unwrap();
            let mut buf = [0u8; 64];
            let n = client.receive(&mut buf).unwrap();
            // Echo back
            client.send(&buf[..n]).unwrap();
        });

        let mut client = TcpClient::connect(&addr).unwrap();
        let msg = b"hello halcon";
        client.send(msg).unwrap();

        let mut buf = [0u8; 64];
        let n = client.receive(&mut buf).unwrap();
        assert_eq!(&buf[..n], msg);

        client.close();
        handle.join().unwrap();
    }

    #[test]
    fn test_tcp_string_protocol() {
        let server = TcpServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();

        let handle = thread::spawn(move || {
            let mut client = server.accept().unwrap();
            let received = client.receive_string().unwrap();
            assert_eq!(received, "test message");
            client.send_string("reply ok").unwrap();
        });

        let mut client = TcpClient::connect(&addr).unwrap();
        client.send_string("test message").unwrap();
        let reply = client.receive_string().unwrap();
        assert_eq!(reply, "reply ok");

        client.close();
        handle.join().unwrap();
    }

    #[test]
    fn test_serial_config() {
        let config = SerialConfig::new("/dev/ttyUSB0", 115200)
            .with_data_bits(8)
            .with_stop_bits(1)
            .with_parity("none");

        assert_eq!(config.port, "/dev/ttyUSB0");
        assert_eq!(config.baud_rate, 115200);
        assert_eq!(config.data_bits, 8);
        assert_eq!(config.stop_bits, 1);
        assert_eq!(config.parity, "none");
    }
}
